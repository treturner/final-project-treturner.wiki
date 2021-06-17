The `1_collect_data.py` script utilizes multiple scripts in the lib module to record screen data and keyboard input, process image data, and then save data into a numpy array for later training. 

### Imports
Accesses modules from the custom lib module 
```py
import cv2
import lib
import numpy as np
import os
import time

from lib.direct_keys import PressKey
from lib.get_keys import key_check
from lib.grab_screen import grab_screen
```

### Output arrays (lines 10-20)
Defining the output arrays that are added as labels to each sample of the dataset: the image data. 
```py
w =  [1,0,0,0,0,0,0,0,0,0,0]
s =  [0,1,0,0,0,0,0,0,0,0,0]
a =  [0,0,1,0,0,0,0,0,0,0,0]
d =  [0,0,0,1,0,0,0,0,0,0,0]
wa = [0,0,0,0,1,0,0,0,0,0,0]
wd = [0,0,0,0,0,1,0,0,0,0,0]
sa = [0,0,0,0,0,0,1,0,0,0,0]
sd = [0,0,0,0,0,0,0,1,0,0,0]
h =  [0,0,0,0,0,0,0,0,1,0,0]
wh = [0,0,0,0,0,0,0,0,0,1,0]
nk = [0,0,0,0,0,0,0,0,0,0,1]
```

### keys_to_output (lines 22-47)
* **parameter:** keys is equal to a list that is returned from calling lib.get_keys.key_check. lib.get_keys.key_check essentially records which keys are held down during the functions call.
* **function:** mimic the functions of [one-hot-encoding](https://hackernoon.com/what-is-one-hot-encoding-why-and-when-do-you-have-to-use-it-e3c6186d008f) to label keyboard data based on desired inputs. 
* **output:** a list that is comprised of zeros with a one in the index corresponding to a specific input. 
```py
def keys_to_output(keys):
  # will be our returned array based on the keys pressed
  output = [0,0,0,0,0,0,0,0,0,0,0]

  # output is assigned to whatever predefined array based on which 
  # characters are in the keys list from lib.get_keys
  if 'W' in keys and 'A' in keys:
    output = wa
  elif 'W' in keys and 'D' in keys:
    output = wd
  elif 'S' in keys and 'A' in keys:
    output = sa
  elif 'S' in keys and 'D' in keys:
    output = sd
  elif 'H' in keys and 'W' in keys:
    output = wh
  elif 'W' in keys:
    output = w
  elif 'S' in keys:
    output = s
  elif 'A' in keys:
    output = a
  elif 'D' in keys:
    output = d
  elif 'H' in keys:
    output = h
  else:
    output = nk
  return output
```

### Checking for data (lines 49-58)
Here the script checks the path in 'file_name' for training_data and loads that data if it exists. This is so that the script can append data to the already existing dataset to increase the amount of data and segregate data collection sessions. 
```py
file_name = 'training_data/training_data.npy'
if os.path.isfile(file_name):
  print('File exists, loading previous data...')

  # Object arrays, like numpy arrays, cannot be loaded if allow_pickle=False
  # This is a workaround to this issue
  np_load_old = np.load
  np.load = lambda *a,**k: np_load_old(*a, allow_pickle=True, **k)
  training_data = list(np.load(file_name))
  np.load = np_load_old
else:
  # initialize the path for a new dataset if there is not training_data present
  print('File does not exist, starting fresh...')
  training_data = []
```

### Main (lines 60-87)
The main function of the script that collects data and saves training_data on an endless loop when not 'paused.'
```py
def main():
  # initializes a countdown timer when the script starts, allowing time to switch to GTA V
  for i in list(range(5))[::-1]:
    print(i+1)
    time.sleep(1)

  paused = False        # variable that tracks the states of the script

  while True:           # endless loop
    if not paused:    # executes while the script is not 'paused'

      # uses lib.grab_screen.grab_screen to record the top-left region of a screen 
      # region may slightly need to be adjusted based on the pixel density of the screen
      # setting 1000 x 800 may solve issues
      screen = grab_screen(region=(0,40,800,600))

      # converts the image to grayscale
      screen = cv2.cvtColor(screen, cv2.COLOR_BGR2GRAY)

      # resizes the image to a size acceptable for a CNN model
      screen = cv2.resize(screen, (80, 60))

      # receives keyboard data and then returns the one-hot-encoded equivalent
      keys = key_check()
      output = keys_to_output(keys)

      # appends data to training_data every 500 frames to prevent 
      # consistent loading, as that greatly reduces performance
      training_data.append([screen, output])
      if len(training_data) % 500 == 0:
        print(len(training_data))
        np.save(file_name, training_data)

  # sets the script state to 'paused' if the char 'T' is pressed
  # this allows one to easily pause and resume collecting data
  keys = key_check()
  if 'T' in keys:
    if paused:
      paused = False
      print('Unpausing...')
      time.sleep(1)
    else:
      print('Pausing...')
      paused = True
      time.sleep(1)
```