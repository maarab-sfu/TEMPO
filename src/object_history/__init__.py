"""Follow a queried object through a long fixed-camera video.

The pipeline answers questions such as "who took the laptop that was left on the
table?" in four stages:

1. ``scan``     - sample the video (about 1 frame per second) and detect the
                  queried object and people with SAM 3.1.
2. ``stays``    - group detections into resting episodes ("stays") at a fixed
                  place and decide, for every sample, whether the object is
                  seen, hidden behind someone, or gone.
3. ``handoff``  - re-decode the video densely around each placement and removal,
                  track the object, and find the person who handled it and
                  where that person went.
4. ``report``   - assemble a cited timeline and answer the question.
"""
