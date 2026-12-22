"""Recreate the two training-loss figures from the archived optimizer traces."""

from collections import defaultdict, deque
import csv
import math
import subprocess

from .settings import ROOT, WORK


def averages(losses):
    window = deque(maxlen=30)
    for loss in losses:
        window.append(loss)
        yield math.fsum(window) / len(window)


def main():
    losses = defaultdict(list)
    with (ROOT / "results/training-loss.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            losses[row["model"]].append(float(row["loss"]))

    template = (ROOT / "figures/training-loss.tex").read_text()
    output = WORK / "figures"
    output.mkdir(parents=True, exist_ok=True)
    rates = ("1e-5", "5e-5", "1e-4", "5e-4")
    for target in ("uniform", "proportional"):
        for index, rate in enumerate(rates):
            series = averages(losses[f"{target}-2100-{rate}"])
            data = "".join(f"{step}\t{loss:.9f}\n" for step, loss in enumerate(series, 1))
            (output / f"{target}-{index}.tsv").write_text("step\taverage\n" + data)

        end = list(averages(losses[f"{target}-600-1e-5"]))[-1]
        figure = (template.replace("@TARGET@", target.capitalize())
                  .replace("@target@", target).replace("@END@", f"{end:.9f}"))
        source = output / f"training-loss-{target}.tex"
        source.write_text(figure)
        subprocess.run(
            ["latexmk", "-pdf", "-halt-on-error", "-interaction=nonstopmode", source.name],
            cwd=output,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        print(source.with_suffix(".pdf").relative_to(ROOT))


if __name__ == "__main__":
    main()
