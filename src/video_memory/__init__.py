"""Video memory: built once per video, answers questions about people, scenes and objects.

people.py    link per-second person detections into tracks (who is where, when)
colors.py    name clothing colours from pixels
describe.py  Qwen2.5-VL descriptions of people and of short scene windows
build.py     build and store the memory for a video
ask.py       route a question and answer it from the memory
"""
