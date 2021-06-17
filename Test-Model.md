The `4_test_model.py` script records screen data much like the `1_collect_data.py` script, but instead of adding that information to our dataset, the script runs that image through our trained Keras model to get a prediction out. 

### Imports 
Accesses modules from the custom lib module and from keras.models load_model to load the weights of our model.
```py
import cv2
import keras
import numpy as np
import os
import time

from lib.direct_keys import PressKey, ReleaseKey, W, A, S, D, H, SHIFT
from lib.get_keys import key_check
from lib.grab_screen import grab_screen
from keras.models import load_model
```

### Constants and parameters (lines 11-16)
Defines the size of our image data so that it can be pushed through our model.
```py 
WIDTH = 80
HEIGHT = 60
# the model that will be loaded for predicting
model_name = 'proportionate.h5'

# the path that that our saved models are loaded from
model_path = 'saved_models/' + model_name
model = load_model(model_path)
```

### Action functions (lines 18-91)
These are the functions that will send input to our game through lib.direct_keys.PressKey and lib.direct_keys.ReleaseKey. Below is a truncated version of this section in the script. 
```py
def forw():
  PressKey(W)
  ReleaseKey(A)
  ReleaseKey(S)
  ReleaseKey(D)
  ReleaseKey(H)
  PressKey(SHIFT)

def back():
  ReleaseKey(W)
  ReleaseKey(A)
  PressKey(S)
  ReleaseKey(D)
  ReleaseKey(H)

      ...

def forw_punch():
  PressKey(W)
  ReleaseKey(A)
  ReleaseKey(S)
  ReleaseKey(D)
  PressKey(H)
  PressKey(SHIFT)
```

### Main (lines 93-128)
The main function of the script that takes screen data and saves runs that through the loaded Keras model to make a prediction for GTA V on an endless loop.
```py
def main():
  # initializes a countdown timer when the script starts, allowing time to switch to GTA V
  for i in list(range(5))[::-1]:
    print(i+1)
    time.sleep(1)

  while True:
    # uses lib.grab_screen.grab_screen to record the top-left region of a screen 
    # region may slightly need to be adjusted based on the pixel density of the screen
    # setting 1000 x 800 may solve issues
    screen = grab_screen(region=(0,40,1000,800))

    # converts the image to grayscale
    screen = cv2.cvtColor(screen, cv2.COLOR_BGR2GRAY)

    # resizes the image to a size acceptable for a CNN model
    screen = cv2.resize(screen, (80, 60))

    # uses model.predict to return a list containing the 
    # probability that each of the 11 actions is taken
    prediction = model.predict([screen.reshape(-1,WIDTH,HEIGHT,1)])[0]
    print(prediction)

    # np.around() takes each element and rounds it to a 1 or 0 
    # based on the probability predicted 
    moves = list(np.around(prediction))
      
    # the resulting moves list is checked against our one-hot-encoded list 
    # of actions and then that matching action function is called from above
    if moves == [1,0,0,0,0,0,0,0,0,0,0]:
      forw()
    elif moves == [0,1,0,0,0,0,0,0,0,0,0]:
      back()
    elif moves == [0,0,1,0,0,0,0,0,0,0,0]:
      left()
    elif moves == [0,0,0,1,0,0,0,0,0,0,0]:
      right()
    elif moves == [0,0,0,0,1,0,0,0,0,0,0]:
      forw_left()
    elif moves == [0,0,0,0,0,1,0,0,0,0,0]:
      forw_right()
    elif moves == [0,0,0,0,0,0,1,0,0,0,0]:
      back_left()
    elif moves == [0,0,0,0,0,0,0,1,0,0,0]:
      back_right()
    elif moves == [0,0,0,0,0,0,0,0,1,0,0]:
      punch()
    elif moves == [0,0,0,0,0,0,0,0,0,1,0]:
      forw_punch()
```