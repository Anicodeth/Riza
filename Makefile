.PHONY: test run live serve
test:
	python -m unittest discover -s tests -v
run:
	python -m lab run
live:
	python -m lab run --live
serve:
	python -m http.server 8080 --directory website
