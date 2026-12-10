# Rock-Paper-Scissors-Lizard-Spock with hand tracking

A program that reads hands from a webcam, counts the fingers, recognises gestures and plays Rock-Paper-Scissors-Lizard-Spock against the computer or between 2 or 3 players. It was made for Lab 4 of the [4EISA] Image Processing course (challenge: counting fingers and recognising gestures).

## What it does

- Detects the hands and draws their skeleton (MediaPipe HandLandmarker, 21 points per hand).
- Counts the raised fingers on all the hands, with no limit (6 hands = up to 30 fingers).
- Recognises 5 gestures: rock, paper, scissors, lizard and Spock. The gesture seen is written at the bottom left of the screen.
- Recognises a movement (a wave of the hand), which starts the game.
- Plays against the computer, or with 2 or 3 players.

## Files

- `Projet-Rock_paper_scissors.py`: the program.
- `hand_landmarker.task`: the MediaPipe model used for hand detection. It must stay in the same folder as the program.

## Installation

You need Python 3 and a webcam.

```
pip install mediapipe opencv-python
```

If `hand_landmarker.task` is missing, download it in the project folder:

```
curl -o hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
```

## Run

```
python3 Projet-Rock_paper_scissors.py
```

The program uses the camera number 1. If it does not open, change `cv2.VideoCapture(1)` to `cv2.VideoCapture(0)` in the code (0 is usually the built-in webcam). Press **Escape** to quit.

## How to play

1. **Start:** wave at the camera with an open hand.
2. **Number of players:** during 3 seconds, show 1, 2 or 3 fingers. 0 or 1 finger means a game against the computer.
3. **Number of rounds:** during 3 seconds, show 1 to 10 fingers (3 rounds if you show nothing).
4. **Each round:** a countdown goes from 5 to 0. At 0, the program reads your gesture. The computer picks its gesture at random and shows it on the right of the screen.
5. **Result:** your hand turns green if you win the round and red if you lose. The score is shown at the top.

With several players, the hands are given to the players by their position on the screen: player 1 on the left, player 2 on the right and player 3 in the middle.

## Gestures

| Gesture | How to make it |
|---|---|
| Paper | The four fingers are extended. |
| Spock | The four fingers are extended, with a big gap between the middle and ring fingers. |
| Scissors | Only the index and middle fingers are extended. |
| Rock | Closed fist. |
| Lizard | Fingers half folded, like a beak. |

## Game rules

- Scissors beat paper and lizard.
- Paper beats rock and Spock.
- Rock beats lizard and scissors.
- Lizard beats Spock and paper.
- Spock beats scissors and rock.

Each player gets one point for each opponent beaten. The player with the most points at the end of the rounds wins.

## Known limits

- Finger counting works best when the hand is upright. It is less reliable when the hand is upside down.
- Gestures must be made clearly, especially lizard and Spock.
- The hands are given to the players by their position, so the players are swapped if two hands cross.
- The program was tested on macOS with Python 3.13. Lighting conditions and frame rate were not measured.

## Credits

- Hand detection: [MediaPipe HandLandmarker](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker/python) by Google.
- Camera, image and drawing: OpenCV.
- Part of the code was written with Claude Sonnet 5.5 (Anthropic). The details are in the appendix of the report.