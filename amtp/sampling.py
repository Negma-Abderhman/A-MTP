"""Distribution-preserving speculative verification (Leviathan et al., 2023; Chen et al., 2023)."""
import torch


def to_probs(logits, temperature):
    """Temperature-scaled probabilities; identical processing is applied to draft and target."""
    return torch.softmax(logits / temperature, dim=-1)


def sample(probs, gen):
    return int(torch.multinomial(probs, 1, generator=gen).item())


def verify(draft_tokens, q_probs, p_logits, temperature, gen):
    """Verify k draft tokens against the target.

    draft_tokens : list[int] of length k, sampled from q_probs (or argmax if greedy)
    q_probs      : (k, V) draft probabilities, or None when temperature == 0
    p_logits     : (k + 1, V) target logits at the k draft positions plus one bonus position
    Returns (n_accepted, emitted_tokens) where emitted = accepted prefix + 1 target token.

    Sampling case: token i is accepted with probability min(1, p_i(x)/q_i(x)); on the first
    rejection a token is drawn from norm(max(0, p_i - q_i)); if all k are accepted a bonus
    token is drawn from p_{k+1}. The emitted tokens are then exactly distributed as
    target-only sampling. Greedy case: accept while the target argmax equals the draft token.
    """
    k = len(draft_tokens)
    if temperature == 0:
        tgt = p_logits.argmax(-1).tolist()
        n = 0
        while n < k and tgt[n] == draft_tokens[n]:
            n += 1
        return n, draft_tokens[:n] + [tgt[n]]

    p = to_probs(p_logits, temperature)
    if k > 0:
        idx = torch.arange(k, device=p.device)
        toks = torch.tensor(draft_tokens, device=p.device)
        pt, qt = p[idx, toks], q_probs[idx, toks]
        u = torch.rand(k, generator=gen, device=p.device)
        rejected = (u * qt > pt).nonzero()
        n = int(rejected[0].item()) if rejected.numel() else k
    else:
        n = 0
    if n < k:
        res = torch.clamp(p[n] - q_probs[n], min=0.0)
        z = res.sum()
        res = res / z if z > 0 else p[n]  # z == 0 only if p == q at this position
        return n, draft_tokens[:n] + [sample(res, gen)]
    return k, draft_tokens + [sample(p[k], gen)]


def exact_step_distribution(p, q):
    """Closed-form distribution of the first emitted token after one verification step.

    Accepted mass is min(p, q); rejected mass (1 - sum min(p, q)) goes to the residual.
    Should equal p up to floating-point error; used as a numerical fidelity check.
    """
    acc = torch.minimum(p, q)
    res = torch.clamp(p - q, min=0.0)
    z = res.sum()
    out = acc + (1.0 - acc.sum()) * (res / z if z > 0 else p)
    return out
