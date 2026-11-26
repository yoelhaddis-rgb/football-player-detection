# Finding football players in TV footage

A personal project where I test how well two ready-made AI models find players in football TV images. I measured the results, looked at where the models fail, and checked how much my own hand-drawn labels change the score.

## In short

- I tested two models, YOLO11n (small, fast) and YOLO11m (bigger, slower), on 580 images from 58 football clips.
- The bigger model finds more players, but takes about four times as long.
- Both models struggle with players who are far away and look small.
- I labelled 30 images myself. My score was much lower than the official one, partly because I drew my boxes loosely. This taught me that the answer key you measure against matters as much as the model.

## What this project shows

- Setting up a fair test: same images, same settings, everything written down so someone else can repeat it.
- Writing the scoring code myself, and checking it against a well-known library. Both gave the same numbers.
- Looking at the mistakes, not only at one score.
- Working with data that is too big to download: I read only the small parts I needed from an 11 GB file.
- Python, automatic tests, and checks that run on GitHub for every change.

## Results

Both models ran on the same 580 images, from the SoccerNet dataset.

| Model | Score at IoU 0.50 (AP) | Stricter score, IoU 0.50–0.95 (AP) | Time per image |
| --- | ---: | ---: | ---: |
| YOLO11n | 0.886 | 0.557 | 31 ms |
| YOLO11m | 0.922 | 0.625 | 124 ms |

Times were measured on a Mac with an Apple chip.

![Scores of both models on the same 580 images](docs/images/models.svg)

**Small players are the hard part.** YOLO11m found about 97% of the players taller than 100 pixels. For players shorter than 50 pixels it found only about 69%.

![Share of players found, by player size](docs/images/recall-by-size.svg)

The models only know the word "person". They can't tell a player from a referee. In my scoring, I count players and goalkeepers. A box around a referee is ignored.

*What do the scores mean?* A box counts as correct when it overlaps enough with the official box. The overlap is called IoU: the area the two boxes share, divided by the area they cover together. AP is one number that sums up how well the model does at every confidence level.

## What I did

1. **Looked at the data first.** The dataset (SoccerNet GSR-2025) is one 11 GB zip file. I wrote a small tool that reads only the parts I needed.
2. **Picked the test images.** From each clip I took 10 images, spread evenly. The list is saved in this repository, so anyone gets the same images.
3. **Ran both models** as they come, with no extra training and the same settings.
4. **Scored them** with my own code. I checked it against pycocotools, and the results matched.
5. **Looked at the mistakes.** At a confidence of 0.25, YOLO11m missed 493 players and gave 1,160 false alarms. Simple rules sorted these into groups. For example, 238 misses had a box that sat slightly in the wrong place, and 474 false alarms were probably people outside the pitch. These groups are rough guesses from rules. Checking a sample of 40 mistakes by hand is the one step still open.

![What goes wrong: misses and false alarms by group](docs/images/errors.svg)

## My own labels

I labelled 30 images with Label Studio before I looked at the official labels, and drew 515 boxes. Then I scored both models on those 30 images, once with my labels and once with the official ones.

| Model | My first labels | My fixed labels | Official labels |
| --- | ---: | ---: | ---: |
| YOLO11n | 0.2064 | 0.2076 | 0.8544 |
| YOLO11m | 0.2741 | 0.2779 | 0.8927 |

My scores are much lower. My boxes often had extra space around the players. In one image I made three boxes tighter. With the same model predictions, each model then got one more correct match.

![Same predictions scored with my labels and with the official labels](docs/images/my-labels-vs-official.svg)

This does not explain the whole gap. My labels and the official ones also differ in which people they include.

## What I would do next

Check the 40 sample mistakes by hand, pick one fix, and test it with the same scoring rules.

## Run it yourself

- [Step-by-step guide with all commands](docs/reproduce.md)
- [List of the 580 test images](splits/eval_frames.json) and [the 30 images I labelled](splits/manual_frames.json)
- [Automatic checks (CI)](.github/workflows/python.yml), on Python 3.11 and 3.13

The repository holds the code, tests, image lists and summary numbers. The images, labels and model files stay on my own computer, because SoccerNet data is meant for research only. To rerun everything, request access through SoccerNet.

*I built the code together with AI assistants. A second model reviewed each change before it was merged. You can see this in the pull requests.*
