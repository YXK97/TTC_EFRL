"""Pull Q/R for the steering experiments. O/P are local.

Keep the existing N watcher running with the defaults. Only specify Q R N
when taking over N after stopping its previous watcher.
"""
if __package__:
    from .sync_efg import main as sync
else:
    from sync_efg import main as sync


def main():
    return sync(defaults="QR", allowed="QRN", description=__doc__)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        pass
