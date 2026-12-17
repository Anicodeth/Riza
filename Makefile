.PHONY: test integrity run live serve
test:
	python -m unittest discover -s tests -v
integrity:
	python -m lab integrity
run:
	python -m lab run
live:
	python -m lab run --live
serve:
	cd website && npm install && npm run dev
