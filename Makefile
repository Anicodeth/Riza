.PHONY: test run live serve
test:
	python -m unittest discover -s tests -v
run:
	python -m lab run
live:
	python -m lab run --live
serve:
	cd website && npm install && npm run dev
