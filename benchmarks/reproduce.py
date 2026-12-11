"""Compatibility entry point. The public CLI is python -m recharge reproduce."""

import sys

from recharge.__main__ import main
from recharge.reproduction import archive_averages, replay_peng, replay_xjtu, reproduce, write_article_tables
from recharge.verification import verify_outputs


if __name__ == "__main__":
    main(["reproduce", *sys.argv[1:]])
