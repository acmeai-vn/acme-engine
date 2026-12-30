# syntax=docker/dockerfile:1

FROM rust:1.89-slim-bookworm AS builder
WORKDIR /build
COPY Cargo.toml Cargo.lock ./
COPY src ./src
RUN cargo build --release

FROM debian:bookworm-slim AS runtime
RUN useradd --create-home --shell /usr/sbin/nologin acme
COPY --from=builder /build/target/release/acme-engine /usr/local/bin/acme-engine
USER acme
WORKDIR /home/acme
EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/acme-engine"]
CMD ["--help"]
