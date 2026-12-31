"""Capture a tiny CPU policy's buffered response across a PyTorch checkpoint."""

from io import BytesIO

import torch

from rewardcheck import async_rollout, parity


def main():
    torch.manual_seed(9)
    policy = torch.nn.Embedding(4, 4)
    optimizer = torch.optim.SGD(policy.parameters(), lr=0.1)
    versions, spans, tokens, scores = {}, [], [], []
    request, attempt = "r7", 1
    prompt = 2

    @torch.no_grad()
    def generate(version, step, count):
        # Attach the revision when these tokens are emitted. Keep earlier spans.
        versions[version] = step
        start = len(tokens)
        for _ in range(count):
            prev = tokens[-1] if tokens else prompt
            logps = policy.weight[prev].log_softmax(-1)
            token = torch.multinomial(logps.exp(), 1).item()
            tokens.append(token)
            scores.append(logps[token].item())
        spans.append(async_rollout.Span(request, attempt, start, len(tokens), version, ready=step))

    def update(model, opt, inputs, actions):
        opt.zero_grad()
        logps = model(torch.tensor(inputs)).log_softmax(-1)
        chosen = logps[torch.arange(len(inputs)), actions]
        (-chosen.mean()).backward()
        opt.step()
        return chosen.detach().tolist()

    generate("v10", 10, 3)
    # Another batch updates the policy while this request is in flight.
    update(policy, optimizer, [1], [2])
    generate("v11", 11, 2)

    # Record planned work outside the checkpoint so a dropped buffer is observable.
    plan = [async_rollout.Work(request, "retained", attempt)]
    buffer = [(request, attempt, tokens, scores)]
    snapshot = BytesIO()
    torch.save(
        {
            "step": 10,
            "model": policy.state_dict(),
            "optimizer": optimizer.state_dict(),
            "buffer": buffer,
        },
        snapshot,
    )
    snapshot.seek(0)
    saved = torch.load(snapshot, weights_only=True)
    learner = torch.nn.Embedding(4, 4)
    learner.load_state_dict(saved["model"])
    opt = torch.optim.SGD(learner.parameters(), lr=0.1)
    opt.load_state_dict(saved["optimizer"])

    uses, events = [], []
    step = saved["step"]
    for key, accepted, response, sampled in saved["buffer"]:
        step += 1
        trained = update(learner, opt, [prompt, *response[:-1]], response)
        # Reuse the response coordinates. This mixed-version row has no single scoring snapshot.
        (row,) = parity.from_arrays(
            keys=[key], prompts=[[prompt]], responses=[response], rollout=[sampled], actor=[trained]
        ).rows
        uses.append(async_rollout.Use(row.key, accepted, step, len(row.tokens)))
        events.append(async_rollout.Event(row.key, accepted, step))

    versions_report = async_rollout.check_versions(spans, versions, uses, max_age=1)
    resume_report = async_rollout.check_resume(plan, events, checkpoint_step=saved["step"])
    versions_report.assert_ok(require=("intervals", "age", "availability"))
    resume_report.assert_ok(require=("membership", "attempts", "commits", "boundary"))
    print(versions_report)
    print(resume_report)


if __name__ == "__main__":
    main()
