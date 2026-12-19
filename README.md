# so101-experiments
High-level interface to move our SO-101 arm with the keyboard.

## Requirements
```bash
pip install -r requirements.txt
```
and Python 3.12.

## Start
```bash
python3 keyboard_joint_control.py
```

```bash
python3 keyboard_ee_control.py
```

### Hand tracking (2D end-effector control from the webcam)
Hand detection uses [LFM2.5-VL-450M-Hand-Analysis](https://huggingface.co/extended-body/LFM2.5-VL-450M-Hand-Analysis),
a small vision-language model that finds hands and tells open from closed ones, run locally by llama.cpp
(downloaded from Hugging Face on first run):
```bash
brew install llama.cpp
python3 hand_ee_control.py
```
Say "link" to raise the arm to middle height, gripper pointing down; from there the gripper follows your hand.
Say "stop" to take it away from your hand and fold it.
The webcam image is a window onto the YZ plane in front of the arm (`--plane xy` for the arrow-key plane): every place
in it stands for one place of the gripper, so the gripper goes where the palm of your hand is and draws the same shapes.
In the window, a dot marks your palm and a ring the gripper, as wide as the gripper is open: the ring follows the dot.
Both light up while the arm follows your hand. The thin outline is what the arm can reach; beyond it the gripper stays
at the nearest point of the outline. With no hand in sight it rests.
The outline ends 3 cm above the table the base stands on (`--min-height-m`): lower it to pick up flat things. Nothing
else around the arm is known to it. The gripper points down where it can and tilts forward as it gets higher.
An open hand opens the gripper to 50, a fist closes it to 0 (`--open-hand-gripper`, `--closed-hand-gripper`),
once `--gripper-confirmations` detections in a row agree.
The image is 55 cm wide for the gripper: raise `--image-width-m` to make it move farther for the same hand movement.
It moves at up to 25 cm/s, and a faster hand leaves it behind: raise `--max-speed-m-s` if you have room for that.
The motors may be commanded up to 10 degrees ahead of the arm (`--max-relative-joint-deg`): lower it to push less hard
against an obstacle, at the price of trailing your hand more. `--smoothing-s` trades lag for calm.

The two words are recognized by [distil-large-v3.5](https://huggingface.co/distil-whisper/distil-large-v3.5), also run
locally (a 3 GB download on first run). Say "link" on its own: within a sentence it is ignored. "stop" works anywhere
in a sentence, and similar words may trigger it too. A high beep confirms "link", a low one "stop".
If background noise keeps setting off the speech recognition, raise `--speech-level`.
On macOS, allow the terminal app to use the microphone.
"stop" does not freeze the arm, it folds it: press `h` in the window to hold it where it is, even halfway. Both moves
run joint by joint and know nothing about what stands around the arm: keep the space in front of and above it clear.
Voice takes a moment and can mishear you: it is no emergency stop, so keep the power switch within reach.
Say "stop" before quitting too: the motors let go when the program ends, and a raised arm drops.
The two poses are in `ee_control/arm_poses.py`.

The hand model, the code that trained it and how to retrain it are on its
[Hugging Face page](https://huggingface.co/extended-body/LFM2.5-VL-450M-Hand-Analysis).
