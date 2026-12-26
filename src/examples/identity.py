from kplot import plot
from kplot._knum import KNum

def f(x): return x

if __name__ == "__main__":
  plt = plot(
    f,
    5,
    (500, 500)
  )
  plt.show()