setup:
	docker compose --profile setup run --rm download

run:
	docker compose run --rm analyze

build:
	docker compose build analyze
