# How well does YOLO find football players on TV footage?

I'm preparing for an internship at Forward Football. As practice, I tested how well two ready-made detection models find players in football broadcast images. I also labelled 30 images by hand, to see how much the result depends on how the boxes are drawn.

## The short version

- The bigger model (YOLO11m) is more accurate than the small one (YOLO11n). It is also about four times slower.
- Both models miss players who are far away and small.
- My own hand-drawn labels scored much lower than the official labels. Part of the reason is that I drew my boxes loosely.

## Results

I tested both models on the same 580 images from SoccerNet.

| Model | Score at IoU 0.50 (AP) | Stricter score, IoU 0.50–0.95 (AP) | Time per image |
| --- | ---: | ---: | ---: |
| YOLO11n | 0.886 | 0.557 | 31 ms |
| YOLO11m | 0.922 | 0.625 | 124 ms |

The times come from a Mac with an Apple chip. They include opening the image and cleaning up the output.

**Small players are the hard part.** YOLO11m found about 97% of the players taller than 100 pixels. For players shorter than 50 pixels it found only about 69%.

A note on terms: the models only know the word "person". The football players, goalkeepers and referees are all "persons" to them. For the score, I only count players and goalkeepers. Boxes around referees are ignored.

## What I did

1. **Looked at the data first.** The dataset (SoccerNet GSR-2025) is one 11 GB zip file. I wrote a small tool that reads only the parts I needed, so I never had to download the whole file.
2. **Picked the test images.** From each of 58 video clips I took 10 images, spread evenly over the clip. The list is saved in the repository, so anyone gets the same images.
3. **Ran both models.** I used them as they come, without extra training. Same settings for both.
4. **Scored the results.** A detection counts as correct when its box overlaps enough with the official box. "Overlap" here is IoU: the area the two boxes share, divided by the area they cover together. I checked my scoring code against a well-known library (pycocotools). Both gave the same answer.
5. **Looked at the mistakes.** At a confidence of 0.25, YOLO11m missed 493 players and gave 1,160 false alarms. Simple rules sorted these into groups. For example, 238 misses had a box that was placed slightly wrong, and 474 false alarms were probably people outside the pitch. These groups are rough guesses from rules, not facts. I still have to check a sample of 40 mistakes by hand.

## My own labels

I labelled 30 images before I looked at the official labels. I drew 515 boxes in Label Studio. Then I scored both models on those 30 images with my labels, and with the official ones.

| Model | With my first labels | With my fixed labels | With official labels |
| --- | ---: | ---: | ---: |
| YOLO11n | 0.2064 | 0.2076 | 0.8544 |
| YOLO11m | 0.2741 | 0.2779 | 0.8927 |

My scores are much lower. My boxes often had extra space around the players. In one image I made three boxes tighter. With the same model predictions, each model then got one more correct match. So box placement clearly matters, even when the person and the model are looking at the same player.

This does not explain the whole gap. My labels and the official ones also differ in which people they include.

## What I would do next

Finish the check of the 40 mistakes by hand. Then pick one fix, and test it with the same scoring rules.

## Where to find things

- [How to reproduce everything](docs/reproduce.md)
- [List of test images](splits/eval_frames.json) and [list of the 30 images I labelled](splits/manual_frames.json)
- [My labelling instructions (Dutch)](docs/labeling-guide.md)
- [Automatic checks (CI)](.github/workflows/python.yml), which run on Python 3.11 and 3.13

The repository holds the code, tests, image lists and the summary numbers. The images, labels, model files and per-image results stay on my own computer, because SoccerNet data is meant for research only. To rerun this, request access through SoccerNet.

For my own interview practice there is a [Dutch slide deck](docs/interview-presentatie.html). Download it and open it in a browser.

*I wrote the code together with AI assistants. Another model reviewed each change before it was merged. You can see this in the pull requests.*
