.PHONY: test lint evaluate-classical train render

test:
	pytest -q

lint:
	ruff check lanedet tests

evaluate-classical:
	python -m lanedet evaluate-classical --config configs/classical.yaml --split test --limit 300 --examples 3

train:
	python -m lanedet train-unet --config configs/deep.yaml

render:
	python -m lanedet render --image data/raw/test_set/clips/0530/1492626760788443246_0/20.jpg --output docs/images/classical.jpg
