.PHONY: setup demo test download run app report clean
setup:      ## install package + deps
	pip install -e . pytest
demo:       ## full pipeline on synthetic data (offline, ~1-2 min)
	heliowatch demo
test:
	pytest -q
download:   ## fetch real OMNI2 hourly files (needs internet)
	heliowatch download
run:        ## full pipeline on real data (needs data/raw + data/external/icme_rc.csv)
	heliowatch run
app:        ## Streamlit app on real outputs
	streamlit run app/streamlit_app.py
app-demo:
	HELIO_OUT=outputs_demo HELIO_PROC=data/processed_demo streamlit run app/streamlit_app.py
report:     ## report/report.md -> report/report.pdf (+ catalogue appendix)
	python scripts/build_report.py report/report.md -o report/report.pdf
site:       ## outputs/ -> site/index.html (self-contained)
	python scripts/build_site.py
clean:
	rm -rf outputs outputs_demo data/processed_demo data/raw_demo
