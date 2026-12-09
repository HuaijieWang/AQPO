import os

from transformers import AutoTokenizer, BertModel, RobertaModel


def _resolve_text_encoder_type(text_encoder_type):
    if isinstance(text_encoder_type, str):
        return text_encoder_type
    if hasattr(text_encoder_type, "text_encoder_type"):
        return text_encoder_type.text_encoder_type
    if text_encoder_type.get("text_encoder_type", False):
        return text_encoder_type.get("text_encoder_type")
    raise ValueError("Unknown type of text_encoder_type: {}".format(type(text_encoder_type)))


def _load_local_or_download(loader, name, local_files_only_loader):
    local_dir = os.path.join("checkpoints", name)
    if os.path.isdir(local_dir) and os.listdir(local_dir):
        return local_files_only_loader(local_dir)
    os.makedirs(local_dir, exist_ok=True)
    obj = loader(name)
    obj.save_pretrained(local_dir)
    return obj


def get_tokenlizer(text_encoder_type):
    text_encoder_type = _resolve_text_encoder_type(text_encoder_type)
    return _load_local_or_download(
        AutoTokenizer.from_pretrained,
        text_encoder_type if text_encoder_type == "bert-base-uncased" else "bert-base-uncased",
        lambda path: AutoTokenizer.from_pretrained(path, local_files_only=True),
    )


def get_pretrained_language_model(text_encoder_type):
    if text_encoder_type == "bert-base-uncased":
        return _load_local_or_download(
            BertModel.from_pretrained,
            text_encoder_type,
            lambda path: BertModel.from_pretrained(path, local_files_only=True),
        )
    if text_encoder_type == "roberta-base":
        return RobertaModel.from_pretrained(text_encoder_type)
    raise ValueError("Unknown text_encoder_type {}".format(text_encoder_type))
