"""tiny randomly initialised bert so no test downloads anything, shared by the transformer and app tests"""

import torch
from transformers import BertConfig, BertForSequenceClassification, BertTokenizer

from complaint_sorter.transformer import BertClassifier

# the vocab is written by hand from the words of the nine hand made complaints
WORDS = ("the debt collector keeps calling me about a i do not owe called my work an old collection account agency "
         "threatened to sue over that is mine mortgage servicer lost escrow payment and charged late fee company "
         "refused loan modification started foreclosure shortage on after transfer credit card was twice bank "
         "dispute raised interest rate without notice unauthorized charge statement reversed").split()
VOCAB = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + sorted(set(WORDS))
THREE = ["credit_card", "debt_collection", "mortgage"]


def tiny(classes=THREE, max_length=32, seed=0) -> BertClassifier:
    tok = BertTokenizer(vocab={w: i for i, w in enumerate(VOCAB)}, do_lower_case=True)  # word piece over the hand vocab
    torch.manual_seed(seed)  # the random init depends on the torch seed
    config = BertConfig(vocab_size=len(VOCAB), hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                        intermediate_size=64, max_position_embeddings=64, num_labels=len(classes),
                        id2label=dict(enumerate(classes)), label2id={c: i for i, c in enumerate(classes)})
    return BertClassifier(BertForSequenceClassification(config), tok, max_length)
