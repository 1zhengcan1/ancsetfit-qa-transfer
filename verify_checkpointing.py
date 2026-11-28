"""Check that the MPNet memory optimization preserves gradients and outputs."""
import torch
from experiment import Encoder,seed_all,dump,ROOT,close_encoder

def main():
    seed_all(42);enc=Encoder();enc.model.train()
    texts=['The answer clearly addresses the question.','The answer does not give the requested information.']
    chosen=['encoder.relative_attention_bias.weight','encoder.layer.0.attention.attn.q.weight','encoder.layer.11.output.dense.weight']
    parameters=dict(enc.model.named_parameters())
    assert all(n in parameters for n in chosen)
    seed_all(123);first=enc.forward_tokens(enc.tokens(texts));first.square().mean().backward()
    expected={n:parameters[n].grad.detach().clone() for n in chosen};output=first.detach().clone()
    enc.model.zero_grad(set_to_none=True);del first;enc.enable_checkpointing()
    seed_all(123);second=enc.forward_tokens(enc.tokens(texts));second.square().mean().backward()
    differences={n:float((parameters[n].grad-expected[n]).abs().max()) for n in chosen}
    delta=float((second-output).abs().max())
    assert delta<1e-5 and max(differences.values())<1e-5,(delta,differences)
    assert all(torch.isfinite(parameters[n].grad).all() for n in chosen)
    dump(ROOT/'results/checkpointing_verification.json',{'forward_max_abs_difference':delta,'gradient_max_abs_difference':differences,'dtype':'float32','dropout_seed':123})
    print('Checkpointing gradients and outputs match:',delta,differences,flush=True)
    close_encoder(enc)

if __name__=='__main__':main()
