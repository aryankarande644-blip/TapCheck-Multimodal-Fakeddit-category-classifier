
import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import AutoModel, AutoTokenizer
from torchvision import models, transforms

from preprocessing import clean_text, prepare_image


DEVICE = torch.device("cpu")

CHECKPOINT_PATH = "models/best_model.pt"
TOKENIZER_PATH = "models/roberta_tokenizer"


class CosineFusionModel(nn.Module):

    def __init__(self):
        super().__init__()

        # RoBERTa text encoder
        self.text_encoder = AutoModel.from_pretrained(
            "roberta-base"
        )

        # ResNet50 image encoder
        self.image_encoder = models.resnet50(
            weights=None
        )

        self.image_encoder.fc = nn.Identity()

        # Feature projection layers
        self.text_projection = nn.Sequential(
            nn.Linear(768, 256),
            nn.ReLU()
        )

        self.image_projection = nn.Sequential(
            nn.Linear(2048, 256),
            nn.ReLU()
        )

        # Fusion classifier
        self.classifier = nn.Sequential(
            nn.Linear(513, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 6)
        )

    def forward(self, input_ids, attention_mask, images):

        # Text feature extraction
        text_outputs = self.text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        token_embeddings = text_outputs.last_hidden_state

        mask = attention_mask.unsqueeze(-1).float()

        text_features = (
            token_embeddings * mask
        ).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)

        # Image feature extraction
        image_features = self.image_encoder(images)

        # Feature projections
        text_projected = self.text_projection(text_features)
        image_projected = self.image_projection(image_features)

        # Cosine similarity
        cosine_sim = F.cosine_similarity(
            text_projected,
            image_projected,
            dim=1
        ).unsqueeze(1)

        # Feature fusion
        fused_features = torch.cat(
            [text_projected, image_projected, cosine_sim],
            dim=1
        )

        logits = self.classifier(fused_features)

        return logits, cosine_sim.squeeze(1)


class TapCheckPredictor:

    def __init__(self):

        print("Loading RoBERTa tokenizer...")

        self.tokenizer = AutoTokenizer.from_pretrained(
            TOKENIZER_PATH,
            local_files_only=True
        )

        print("Building Cosine Fusion architecture...")

        self.model = CosineFusionModel()

        print("Loading trained checkpoint...")

        state_dict = torch.load(
            CHECKPOINT_PATH,
            map_location=DEVICE,
            weights_only=True
        )

        self.model.load_state_dict(
            state_dict,
            strict=True
        )

        self.model.to(DEVICE)
        self.model.eval()

        print("TapCheck model loaded successfully!")

        self.image_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    @torch.inference_mode()
    def predict(self, text, image):

        if not text or not text.strip():
            raise ValueError("Please enter text.")

        # Match the official test preprocessing (see preprocessing.py).
        model_text = clean_text(text)

        if not model_text:
            raise ValueError(
                "The text contains no letters after cleaning. "
                "Please enter a headline or caption with words."
            )

        image = prepare_image(image)

        encoding = self.tokenizer(
            model_text,
            max_length=96,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        input_ids = encoding["input_ids"].to(DEVICE)
        attention_mask = encoding["attention_mask"].to(DEVICE)

        image_tensor = self.image_transform(image)
        image_tensor = image_tensor.unsqueeze(0).to(DEVICE)

        logits, cosine_similarity = self.model(
            input_ids,
            attention_mask,
            image_tensor
        )

        probabilities = torch.softmax(logits, dim=1)

        confidence, predicted_class = torch.max(
            probabilities,
            dim=1
        )

        return {
            "predicted_class": int(predicted_class.item()),
            "confidence": float(confidence.item()),
            "probabilities": probabilities[0].tolist(),
            "cosine_similarity": float(cosine_similarity.item()),
            "model_text": model_text
        }
