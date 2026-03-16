import torch
import open_clip


class CLIPModelWrapper:
    def __init__(
        self,
        model_name="ViT-B-32",
        pretrained="laion2b_s34b_b79k",
        device=None,
    ):

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # Load model
        self.model, self.preprocess = open_clip.create_model_from_pretrained(
            model_name,
            pretrained=pretrained
        )
        

        # Tokenizer
        self.tokenizer = open_clip.get_tokenizer(model_name)

        self.model = self.model.to(self.device)
        self.model.eval()

    def encode_images(self, images):

        images = torch.stack([self.preprocess(img) for img in images]).to(self.device)

        with torch.no_grad():
            features = self.model.encode_image(images)

        features = features / features.norm(dim=-1, keepdim=True)

        return features.cpu().numpy()

    def encode_text(self, texts):

        tokens = self.tokenizer(texts).to(self.device)

        with torch.no_grad():
            features = self.model.encode_text(tokens)

        features = features / features.norm(dim=-1, keepdim=True)

        return features.cpu().numpy()


if __name__ == '__main__':
    CLIPModelWrapper()