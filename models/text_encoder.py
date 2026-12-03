import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer


class MedicalTextEncoder(nn.Module):
    """Frozen PubMedBERT encoder; returns the last hidden state, 77 tokens x 768."""

    def __init__(self, model_name="microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext", device="cuda"):
        super().__init__()
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.text_encoder = AutoModel.from_pretrained(model_name).to(self.device)

        self.text_encoder.eval()
        for param in self.text_encoder.parameters():
            param.requires_grad = False

    @torch.no_grad()
    def forward(self, text_list):
        inputs = self.tokenizer(
            text_list,
            padding="max_length",
            max_length=77,
            truncation=True,
            return_tensors="pt"
        ).to(self.device)

        outputs = self.text_encoder(**inputs)

        return outputs.last_hidden_state
