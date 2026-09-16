"""Call the torchrun console entry point with the selected Python interpreter.

Avoid runpy's second execution if a device plugin already imported this module.
"""

from torch.distributed.run import main


if __name__ == "__main__":
    main()
