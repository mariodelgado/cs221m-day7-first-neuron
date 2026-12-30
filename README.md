# CS 221M Day 7: Discovering our first neuron

Discovering our first neuron in GPT-2 small: a lab for 'let's learn mechanistic interpretability, day 7', following Stanford CS 221M Lecture 2.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mariodelgado/cs221m-day7-first-neuron/blob/main/day7_first_neuron.ipynb)

By [@mariodelgado](https://x.com/mariodelgado). Read the [Day 7 thread](https://x.com/mariodelgado/status/2138096543844671503) and the [CS 221M course materials](https://cs221m.github.io/week/1/materials).

## Key findings

- **L0.908 is a digit detector.** Searching for a neuron that responds to math prompts led to neuron 908 in layer 0 of GPT-2 small. Across 38,400 tokens from the public pile-10k dataset, its activation was above 1 on all 1,053 digit tokens and on no other tokens (precision and recall both 1.0). Its mean activation was 3.729 on digit tokens without a leading space, 2.782 on digit tokens with a leading space, and -0.103 on other tokens that were not lone spaces.
- **Controls show that it detects the written form of digits, not math.** L0.908 activated at 3.95 on `12` at the start of "12 apples are in the basket." and at 3.08 on ` 12` in "There are 12 apples in the basket." It also activated on digits in a year (1.57), an address (2.38), and Python code (4.53). On "twelve" in "There are twelve apples in the basket.", its activation was -0.15. Across 167 number-word tokens in the dataset, its mean activation was -0.113.
- **Turning L0.908 off changes very little.** Setting its activation to 0 (ablation) changed the model's predictions just before a digit by a KL divergence of 0.01489, compared with an average of 0.00058 for 20 random layer 0 neurons turned off one at a time. KL divergence measures the difference between two probability distributions. The model's most likely next token stayed the same in 99.066% of positions.
- **Turning L0.908 on increases the probability of digits.** On six prompts with no digits, fixing its activation at 7 raised the average probability that the next token is a digit from 0.0031 to 0.0257. Fixing it at 3.5 gave 0.0036, and fixing a random neuron at 7 gave 0.0029.
- **L0.763 responds to digits with a leading space.** Its mean activation was 2.207 on digit tokens with a leading space and -0.133 on digit tokens without one. It also responds somewhat to lone spaces (mean 0.638). On 11 counting prompts, turning this neuron off reduced the probability of the next number with a leading space from 0.815 to 0.432 and increased the probability of the same number without a space from 0.002 to 0.406. On six control sequences of words, turning it off left both probabilities unchanged at 0.854 and 0.007.

All measurements are in [day7_results.json](day7_results.json).

![Summary of the Day 7 neuron lab](day7_first_neuron_tufte.png)

## Run the lab

Open the notebook in Colab and run all cells. The first cell installs the dependencies. The lab loads GPT-2 small with TransformerLens and runs on a CPU.

To run it locally with Python 3.10 or later:

```bash
pip install -r requirements.txt
python day7_first_neuron.py
python day7_tufte_figure.py
```

Running the lab script overwrites `day7_results.json` and saves a figure as `day7_first_neuron_figure.png`. The Tufte figure script reads `day7_results.json` and downloads the ET Book font on its first run.

## Files

- `day7_first_neuron.ipynb`: executed notebook with explanations and results.
- `day7_first_neuron.py`: the same lab as a Python script.
- `day7_results.json`: recorded measurements.
- `day7_first_neuron_tufte.png` and `day7_first_neuron_tufte@2x.png`: figure in the style of Edward Tufte.
- `day7_tufte_figure.py`: script that draws this figure.

## License

MIT License. See [LICENSE](LICENSE).
