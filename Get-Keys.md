Get keys uses win32api from pywin32 in order to record key inputs and store that into a list. This is all done in the function 'key_check.'
```py
# Citation: Box Of Hats (https://github.com/Box-Of-Hats)

import win32api as wapi
import time

keyList = ["\b"]
for char in "ABCDEFGHIJKLMNOPQRSTUVWXYZ 123456789,.'£$/\\":
  keyList.append(char)

def key_check():
  keys = []
  for key in keyList:
    if wapi.GetAsyncKeyState(ord(key)):
      keys.append(key)
  return keys
```