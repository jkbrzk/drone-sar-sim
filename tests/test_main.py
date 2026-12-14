from dronesar import PROGRAM_NAME, __version__
from dronesar.__main__ import main

def test_main(capsys):
    main()
    captured = capsys.readouterr()
    assert captured.out == f"{PROGRAM_NAME} {__version__}\n"