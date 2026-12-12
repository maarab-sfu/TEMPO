import os

# Every Hugging Face model used here is public, so never send a stored login: an expired
# one makes the Hub answer 401, which transformers reports as "not a valid repository name".
# huggingface_hub reads this once, on import, so it has to be set before anything else in src.
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
