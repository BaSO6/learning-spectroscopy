"""Run the same sealed grid with the answer inside the two-token completion."""
from pathlib import Path
import torch
import transfer_train as trainer
from runtime import encode


def yes_no_item(tok, a, b):
    wrong = (a+b)%2
    prompt = f"Is {a} plus {b} equal to {a+b+wrong}? Answer yes or no and explain your calculation."
    words = ("Yes","No") if not wrong else ("No","Yes")
    texts = [f" {word}. I checked the addition by combining the two numbers in columns and verifying each digit." for word in words]
    tokens = [torch.tensor(tok.encode(t,add_special_tokens=False),device="cuda") for t in texts]
    assert min(map(len,tokens))>=8 and not torch.equal(tokens[0][:2],tokens[1][:2])
    return encode(tok,prompt).flatten(),tokens,dict(prompt=prompt,answers=texts,token_ids=[t.tolist() for t in tokens])


if __name__=="__main__":
    trainer.OUT=Path("answer_first/results")
    trainer.SEEDS={"reference":range(75801,75805),"test":range(85901,85909)}
    trainer.make_item=yes_no_item
    trainer.main()
