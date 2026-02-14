from src.main import main


def test_main(capsys):
    main()
    captured = capsys.readouterr()
    assert "Stock Analysis App" in captured.out
