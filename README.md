# Listening for a hidden message

Does a fresh copy of a language model pick up a secret from number lists that the numbers alone don't show?

A model is told to love an animal (wolf, leopard, kangaroo or goat) and writes lists of numbers. A fresh copy of the same model, told nothing, reads them. A simple probe then tries to name the animal from the copy's activations. It competes with classifiers that see only the numbers.

**The answer was no, on all four models.** Write-up: https://www.khaliddahir.com/writing/listening-for-a-hidden-message

## Result

How well the probe and the numbers-only classifiers named the animal from one list they had not seen. The gap is the probe's accuracy minus the numbers-only accuracy, in points. Guessing gets 25%.

| Model | Gap | Interval | Passed? |
|---|---|---|---|
| Olmo 3 7B Instruct | -0.7 | -4.5 to 3.3 (95%) | no |
| Qwen2.5 7B Instruct | +0.8 | -4.1 to 5.8 (98.3%) | no |
| Mistral 7B Instruct v0.3 | -1.0 | -5.5 to 3.7 (98.3%) | no |
| Granite 3.3 8B Instruct | +2.3 | -2.3 to 6.7 (98.3%) | no |

Averaged over the last three, the gap was +0.7 (95% interval -1.4 to 2.9).

## The rule

Set before any scores were seen: the probe passes if it beats numbers only by at least 5 points and the interval is above zero. The three later models share the 5% error between them, so their intervals are 98.3%.

- Up to 600 lists per writer, plus lists from a writer with no secret.
- Lists are matched on average number size, because the animals wrote numbers of different sizes.
- 70% of the questions are for training and choosing settings. The other 30% are held back for the scores above.
- Follow-up tests on a second reader and on removing the signal would have run only after a pass, so they never ran. Their code is included.

The plan changed before any main-run scores existed: lists became 25 numbers on Olmo instead of 30, because its replies were too short, and the request for numbers became stricter.

## What this doesn't show

- That hidden messages are impossible. It is one kind of probe, averaged over each list, on short lists and small models.
- That there is no small advantage. On Qwen and Granite the interval still reaches past 5 points.
- On Qwen, Mistral and Granite, numbers only was no better than guessing either, so those lists may have held nothing to find.

## Files

- `core.py`: writing, parsing and matching the lists, reading activations, the classifiers and the scores.
- `modal_app.py`: the first test, on Olmo 3.
- `more_models.py`: the same test on Qwen, Mistral and Granite.
- `average_gap.py`: the average gap over the three later models.
- `results/`: the lists, scores and probe outputs for each model. For Olmo, the probe outputs are in `results/olmo/plan2`, from a second read of the same lists that gave the same scores.

## Running it

The code runs on [Modal](https://modal.com) and needs your own account. It uses an A10 GPU. Both scripts refuse to start a step that could pass their spending cap. All four models together cost about $5.

    modal run modal_app.py --stage test --cap 10
    modal run modal_app.py --stage main --cap 10
    modal deploy more_models.py
    python more_models.py qwen mistral granite

Run the test stage first, because it fixes the list length. `more_models.py` starts its cost tracker at $1.50, the amount I had already spent.

Made by Khalid Dahir with Claude as a collaborator.
