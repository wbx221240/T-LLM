import torch.nn.functional as F
import torch.nn as nn
from .similar_utils import *

from .losses import mape_loss, mase_loss, smape_loss

loss_dict = {
    "l1": nn.L1Loss(),
    "smooth_l1": nn.SmoothL1Loss(),
    "ce": nn.CrossEntropyLoss(),
    "mse": nn.MSELoss(),
    "smape": smape_loss(),
    "mape": mape_loss(),
    "mase": mase_loss(),
}


class cmLoss(nn.Module):
    def __init__(self, feature_loss, output_loss, task_loss, task_name, textual_layers, temporal_layers, feature_w=0.01, output_w=1.0, task_w=1.0, text_sup_w=1.0, output_similarity=False):
        super(cmLoss, self).__init__()
        self.task_w = task_w 
        self.output_w = output_w 
        self.feature_w = feature_w 
        self.text_sup_w = text_sup_w

        self.feature_loss = loss_dict[feature_loss]
        self.output_loss = loss_dict[output_loss]
        self.task_loss = loss_dict[task_loss]
        
        self.task_name = task_name
        assert textual_layers % temporal_layers == 0
        self.group_size = textual_layers // temporal_layers
        self.output_similarity = output_similarity
        

    def forward(self, outputs, batch_y, in_sample=None, freq_map=None, batch_y_mark=None):

        outputs_text, outputs_time, intermidiate_feat_time, intermidiate_feat_text = (
            outputs["outputs_text"] if "outputs_text" in outputs else None,
            outputs["outputs_time"] if "outputs_time" in outputs else None,
            outputs["intermidiate_time"] if "intermidiate_time" in outputs else None,
            outputs["intermidiate_text"] if "intermidiate_text" in outputs else None,
        )


        feature_loss = 0
        if intermidiate_feat_text != None and intermidiate_feat_time != None:
            feature_loss = sum(
                [
                    (0.8**idx) * self.feature_loss(feat_time, feat_text)
                    for idx, (feat_time, feat_text) in enumerate(
                        zip(intermidiate_feat_time[::-1], intermidiate_feat_text[::-1])
                    )
                ]
            )

        if outputs_text != None:
            if self.task_name == "long_term_forecast" or self.task_name == "zero_shot_forecast" or self.task_name == "few_shot_forecast":
                output_loss = self.output_loss(outputs_time, outputs_text)
            elif self.task_name == "short_term_forecast":
                output_loss = self.output_loss(in_sample, freq_map, outputs_time, outputs_text, batch_y_mark)
            elif self.task_name == "classification":
                output_loss = self.output_loss(outputs_time, outputs_text)
            elif self.task_name == "imputation":
                output_loss = self.output_loss(outputs_time, outputs_text)
            elif self.task_name == "anomaly_detection":
                output_loss = self.output_loss(outputs_time, outputs_text)
            

        batch_y = batch_y.to(outputs_time.device)

        if self.task_name == "long_term_forecast" or self.task_name == 'zero_shot_forecast' or self.task_name == "few_shot_forecast":
            task_loss = self.task_loss(outputs_time, batch_y) + self.task_loss(outputs_text, batch_y) * self.text_sup_w
        elif self.task_name == "short_term_forecast":
            task_loss = self.task_loss(in_sample, freq_map, outputs_time, batch_y, batch_y_mark)
        elif self.task_name == "classification":
            task_loss = self.task_loss(outputs_time, batch_y)
        elif self.task_name == "imputation":
            task_loss = self.task_loss(outputs_time, batch_y)
        elif self.task_name == "anomaly_detection":
            task_loss = self.task_loss(outputs_time, batch_y)

        total_loss = self.task_w * task_loss + self.output_w * output_loss + self.feature_w * feature_loss

        return total_loss
