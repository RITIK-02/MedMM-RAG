from medclip import MedCLIPModel, MedCLIPVisionModel, MedCLIPTextModel
from PIL import Image
import torch
from torchvision.transforms.functional import to_tensor
import numpy as np
from torchvision import transforms
from transformers import AutoTokenizer

# src/embeddings/image_embedder.py


class ImageEmbedder:
    def __init__(self, device: str | None = None):
        # device selection
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        # load model, put to device
        self.model = MedCLIPModel(vision_cls=MedCLIPVisionModel)
        self.model.to(self.device)
        self.model.eval()
        
        # Load the tokenizer - MedCLIP uses BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext
        self.tokenizer = AutoTokenizer.from_pretrained(
            "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext"
        )

        # preprocess (same as MedCLIP examples)
        self.preprocess = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),  # float32, [0,1]
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

    @torch.no_grad()
    def embed_image(self, image: Image.Image):
        """
        Accepts a PIL.Image.Image and returns a numpy array of shape (1, D).
        """
        if not isinstance(image, Image.Image):
            raise TypeError(f"Expected PIL.Image.Image, got {type(image)}")

        # preprocess and move to device
        pixel_values = self.preprocess(image).unsqueeze(0).to(self.device)  # (1,3,224,224)

        # run model; ensure encode_image accepts pixel_values tensor
        emb = self.model.encode_image(pixel_values)  # torch.Tensor (1, D) typically
        emb = emb.detach().cpu().numpy()             # -> numpy (1, D)
        return emb

    @torch.no_grad()
    def embed_text(self, text: str):
        """
        Accepts a string and returns a numpy array of shape (1, D).
        """
        # Tokenize the text properly
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77  # MedCLIP typically uses 77 as max length like CLIP
        )
        
        # Move input_ids to device
        input_ids = inputs['input_ids'].to(self.device)
        
        # Encode text with the model
        text_emb = self.model.encode_text(input_ids)
        return text_emb.cpu().numpy()

# from medclip import MedCLIPModel, MedCLIPVisionModel, MedCLIPTextModel
# from PIL import Image
# import torch
# from torchvision.transforms.functional import to_tensor
# import numpy as np
# from torchvision import transforms

# # src/embeddings/image_embedder.py


# class ImageEmbedder:
#     def __init__(self, device: str | None = None):
#         # device selection
#         if device is None:
#             self.device = "cuda" if torch.cuda.is_available() else "cpu"
#         else:
#             self.device = device

#         # load model, put to device
#         self.model = MedCLIPModel(vision_cls=MedCLIPVisionModel)
#         self.model.to(self.device)
#         self.model.eval()

#         # preprocess (same as MedCLIP examples)
#         self.preprocess = transforms.Compose([
#             transforms.Resize((224, 224)),
#             transforms.ToTensor(),  # float32, [0,1]
#             transforms.Normalize(
#                 mean=[0.485, 0.456, 0.406],
#                 std=[0.229, 0.224, 0.225],
#             ),
#         ])

#     @torch.no_grad()
#     def embed_image(self, image: Image.Image):
#         """
#         Accepts a PIL.Image.Image and returns a numpy array of shape (1, D).
#         """
#         if not isinstance(image, Image.Image):
#             raise TypeError(f"Expected PIL.Image.Image, got {type(image)}")

#         # preprocess and move to device
#         pixel_values = self.preprocess(image).unsqueeze(0).to(self.device)  # (1,3,224,224)

#         # run model; ensure encode_image accepts pixel_values tensor
#         emb = self.model.encode_image(pixel_values)  # torch.Tensor (1, D) typically
#         emb = emb.detach().cpu().numpy()             # -> numpy (1, D)
#         return emb

#     @torch.no_grad()
#     def embed_text(self, text: str):
#         text_emb = self.model.encode_text([text])
#         return text_emb.cpu().numpy()

