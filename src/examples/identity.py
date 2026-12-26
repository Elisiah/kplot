from math import pi

from kplot import plot
from kplot._knum import KNum

def f(x): return KNum(2, 0) + x + KNum(2, pi)

if __name__ == "__main__":
  plt = plot(
    f,
    5,
    (500, 500)
  )
  plt.show()