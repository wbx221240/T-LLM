import torch
import torch.nn as nn
from einops import rearrange
from peft import LoraConfig, TaskType, get_peft_model
from models.GPT2_arch import AccustumGPT2Model
from transformers import AutoTokenizer, GPT2Config, GPT2Model
from models.DLinear import DLinear
from timm.models.layers import trunc_normal_
import torch.nn.functional as F

# Hidden states: [bs, nc, hd]
class InputHead(nn.Module):
    def __init__(self, input_dim, word_embedding, hidden_dim=768, num_heads=12, num_encoder_layers=1):
        super(InputHead, self).__init__()

        self.embed = nn.Linear(input_dim, hidden_dim)

        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=num_heads)

        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)

        self.cross_attention = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=num_heads)

        self.word_embedding = word_embedding.T


    def forward(self, x): 
        B, N, T = x.shape

        if self.word_embedding.ndim == 2:
            self.word_embedding = self.word_embedding.repeat(B, 1, 1)
        elif self.word_embedding.shape[0] != B:
            self.word_embedding = self.word_embedding[0].repeat(B, 1, 1)

        
        x = self.embed(x)

        x = self.transformer_encoder(x.transpose(0, 1)).transpose(0, 1) 

        
        word_embedding = self.word_embedding
      
        x_time = x

        q = x.transpose(0, 1) 
        k = v = word_embedding.transpose(0, 1) 
        
        x_align, _ = self.cross_attention(q, k, v)
        x_align = x_align.transpose(0, 1)
        

        return x_time, x_align 

class Temporal_Spectral_Joint_Block(nn.Module):
    def __init__(self, configs):
        super(Temporal_Spectral_Joint_Block, self).__init__()
        self.configs = configs
        self.in_sizes = [configs.d_model] +  configs.intermediate_sizes[:-1]
        self.out_sizes = configs.intermediate_sizes
        self.tsjl_layers = nn.ModuleList([Temporal_Spectral_Joint_Layer(seq_len, out_len, configs.pred_len, configs.enc_in, configs.topk, configs.individual) 
                                          for seq_len, out_len in zip(self.in_sizes, self.out_sizes)])
    
    def forward(self, x):
        intermediate_feat = []
        for layer in self.tsjl_layers:
            x = layer(x)
            intermediate_feat.append(x)
        
        return x, intermediate_feat


class Temporal_Spectral_Joint_Layer(nn.Module):
    def __init__(self, seq_len, out_len, pred_len, channels, topk, individual):
        super(Temporal_Spectral_Joint_Layer, self).__init__()
        self.temporal_branch = DLinear(seq_len=seq_len, pred_len=out_len, enc_in=channels, individual=individual)
        
        self.spectral_branch = nn.Sequential(
            Adaptive_Spectral_Block(channels, out_len, topk),
            FrequencyAttentionPooling(channels, out_len)
            )
        
        self.horizon_gating = RichHorizonGate(out_len)

        self.pred_len = pred_len

        
    def forward(self, x_temporal):
        temp_out = self.temporal_branch(x_temporal) 
        spec_out = self.spectral_branch(x_temporal) 

        temp_out = temp_out.permute(0, 2, 1)

        gate = self.horizon_gating(temp_out, self.pred_len)

        output = gate * spec_out.permute(0,2,1) + (1 - gate) * temp_out
        output = output.permute(0, 2, 1)

        output = x_temporal + output

        return output

        

class FrequencyAttentionPooling(nn.Module):
    def __init__(self, enc_in, embed_dim):
        super().__init__() # embed_dim = 768
        self.pooling_weight = nn.Parameter(torch.ones(enc_in, 64, dtype=torch.float32))
        self.freq_attention = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.ReLU(),
            nn.Linear(embed_dim // 2, 1)
        )

    def forward(self, freq_enc_out):

        attn_logits  = self.freq_attention(freq_enc_out)          

       
        attn_weights = F.softmax(attn_logits, dim=2)
        attn_weights = attn_logits / torch.sum(attn_logits, dim=2, keepdim=True)

        pooled_freq  = (freq_enc_out * attn_weights).sum(dim=2)   
        return pooled_freq

class Adaptive_Spectral_Block(nn.Module):
    def __init__(self, channels, output_dim, topk=96):
        super().__init__()
        self.complex_weight_high = nn.Parameter(torch.randn(channels, 2, dtype=torch.float32) * 0.02)
        self.complex_weight = nn.Parameter(torch.randn(channels, 2, dtype=torch.float32) * 0.02)

        trunc_normal_(self.complex_weight_high, std=.02)
        trunc_normal_(self.complex_weight, std=.02)
        self.threshold_param = nn.Parameter(torch.rand(1)) 
        self.dense_proj = nn.Linear(output_dim // 2 + 1, topk)
        self.topk = topk
        self.spec_token_proj = nn.Linear(1, output_dim)
        self.attn = nn.MultiheadAttention(output_dim, num_heads=12)

    def create_adaptive_high_freq_mask(self, x_fft):
        B, _, _ = x_fft.shape

        energy = torch.abs(x_fft).pow(2).sum(dim=-1)

       
        flat_energy = energy.view(B, -1)  
        median_energy = flat_energy.median(dim=1, keepdim=True)[0]  
        median_energy = median_energy.view(B, 1)  

        normalized_energy = energy / (median_energy + 1e-6)

        adaptive_mask = ((normalized_energy > self.threshold_param).float() - self.threshold_param).detach() + self.threshold_param # only threshold will be learned, rather than the energy
        adaptive_mask = adaptive_mask.unsqueeze(-1)

        return adaptive_mask
    
    def align_and_mul(self, x_fft, weight):
        bs, nc_x, lf = x_fft.shape
        nc_w = weight.shape[0]
        nc = max(nc_x, nc_w)

        if nc_x < nc:
            x_fft = torch.cat(
                [
                    x_fft,
                    torch.zeros(
                        bs, nc - nc_x, lf,
                        dtype=x_fft.dtype,
                        device=x_fft.device
                    )
                ],
                dim=1
            )

        if nc_w < nc:
            weight = torch.cat(
                [
                    weight,
                    torch.zeros(
                        nc - nc_w,
                        dtype=weight.dtype,
                        device=weight.device
                    )
                ],
                dim=0
            )

        return x_fft * weight.view(1, nc, 1)


    def forward(self, x_in):
        B, N, C = x_in.shape 
        dtype = x_in.dtype
        x = x_in.to(torch.float32).transpose(1, 2)

        x_fft = torch.fft.rfft(x, dim=1, norm='ortho')

        weight = torch.view_as_complex(self.complex_weight)

        
        x_weighted = self.align_and_mul(x_fft, weight)

        freq_mask = self.create_adaptive_high_freq_mask(x_fft)
        x_masked = x_fft * freq_mask.to(x.device)

        weight_high = torch.view_as_complex(self.complex_weight_high)
        x_weighted2 = self.align_and_mul(x_masked, weight_high)

        x_weighted += x_weighted2

        x_weighted = x_weighted.permute(0, 2, 1) 
        x_weighted = self.dense_proj(torch.abs(x_weighted))

        x = self.spec_token_proj(x_weighted.unsqueeze(-1))
        return x.to(dtype) 

class RichHorizonGate(nn.Module):
    def __init__(self, embed_dim):

        super().__init__()
        self.gate_mlp = nn.Sequential(
            nn.Linear(embed_dim + 1, 64),
            nn.ReLU(),
            nn.Linear(64, embed_dim),
            nn.Sigmoid()
        )

    def forward(self, embedding: torch.Tensor, horizon: int) -> torch.Tensor:

        B, C, N = embedding.size()
        pooled_embed = embedding.mean(dim=2)                               
        horizon_tensor = torch.full((B, 1), float(horizon) / 1000.0, device=embedding.device)

        gating_input = torch.cat([pooled_embed, horizon_tensor], dim=1)     
        gate = self.gate_mlp(gating_input).unsqueeze(-1)                   
        return gate


class Model(nn.Module):
    def __init__(self, configs, device):
        super(Model, self).__init__()
        self.configs = configs
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.task_name = configs.task_name
        self.profiling_mode = False  
        self.group_num = len(configs.intermediate_sizes)
        self.group_size = configs.gpt_layers // configs.temporal_layers
        
        peft_config = LoraConfig(
            task_type=TaskType.FEATURE_EXTRACTION, 
            inference_mode=False, 
            r=configs.r,
            lora_alpha=configs.lora_alpha,
            lora_dropout=configs.lora_dropout,
            target_modules=["c_attn"]
        )
    
        self.task_name = configs.task_name
    
        self.textual_branch = AccustumGPT2Model.from_pretrained('../gpt2', output_attentions=True, output_hidden_states=True)  # loads a pretrained GPT-2 base model
        self.textual_branch.h = self.textual_branch.h[:configs.gpt_layers]
        self.textual_branch = get_peft_model(self.textual_branch, peft_config)

        self.ts_branch = Temporal_Spectral_Joint_Block(configs)
        
        word_embedding = torch.tensor(torch.load(configs.word_embedding_path, weights_only=False)).to(device=device)
        
        for i, (name, param) in enumerate(self.textual_branch.named_parameters()):
            if 'ln' in name or 'wpe' in name or 'lora' in name:
                param.requires_grad = True
            else:
                param.requires_grad = False
        

        self.in_layer = InputHead(configs.seq_len, word_embedding, configs.d_model)
        self.time_proj = nn.ModuleList([nn.Linear(configs.d_model, configs.d_model, bias=False) for hidden_size in configs.intermediate_sizes])

        self.text_proj = nn.ModuleList([nn.Linear(configs.d_model, configs.d_model, bias=False) for _ in range(self.group_num + 1)])
        
        if "forecast" in self.task_name:
            self.out_layer = nn.Linear(configs.d_model, configs.pred_len)

        for layer in (self.textual_branch, self.ts_branch, self.in_layer, self.out_layer):
            layer.to(device=device)
            layer.train()
        
        self.cnt = 0
        

    def forecast(self, x):
        B, L, M = x.shape

        means = x.mean(1, keepdim=True).detach()
        x = x - means
        stdev = torch.sqrt(torch.var(x, dim=1, keepdim=True, unbiased=False) + 1e-5).detach() 
        x /= stdev

        x = rearrange(x, 'b l m -> b m l')

        outputs_time1, outputs_text1 = self.in_layer(x)

        outputs_time, intermidiate_feat_time = self.ts_branch(outputs_time1)
        
        outputs_text, intermidiate_feat_text = self.textual_branch(inputs_embeds=outputs_text1)


        outputs_text += outputs_text1
        intermidiate_feat_text = tuple(map(lambda t: t.unsqueeze(dim=0), intermidiate_feat_text))
        
        aggregated_feat_text = [intermidiate_feat_text[0].squeeze(dim=0)] # embedding feature

        

        if self.group_num == 2:
            for g in range(self.group_num):
                if g % 2:
                    aggregated_feat_text.append(intermidiate_feat_text[g * self.group_size + 1].squeeze(0))
                else:
                    aggregated_feat_text.append(intermidiate_feat_text[(g + 1) * self.group_size].squeeze(0))
        else:
            aggregated_feat_text = [x.squeeze(dim=0) for x in intermidiate_feat_text]

        intermidiate_feat_time = list([self.time_proj[idx](feat) for idx, feat in enumerate(list(intermidiate_feat_time))])
        intermidiate_feat_text = list([self.text_proj[idx](feat) for idx, feat in enumerate(list(aggregated_feat_text))])

        outputs_time = self.out_layer(outputs_time[:, -M:, :])
        outputs_text = self.out_layer(outputs_text[:, -M:, :])

        outputs_time = rearrange(outputs_time, 'b m l -> b l m')
        outputs_text = rearrange(outputs_text, 'b m l -> b l m')

        outputs_text = outputs_text * stdev + means
        outputs_time = outputs_time * stdev + means

        return {
            'outputs_text': outputs_text, 
            'outputs_time':outputs_time, 
            'intermidiate_time':intermidiate_feat_time, 
            'intermidiate_text':intermidiate_feat_text, 
        }

    def forward(self, x, mask=None):
        if "forecast" in self.task_name:
            output = self.forecast(x)
        return output
