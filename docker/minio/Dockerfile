# MinIO community edition is source-only since 2025-10 (github.com/minio/minio README, "Source-Only Distribution").
# Builds the last community release, RELEASE.2025-10-15T17-29-55Z (commit 9e49d5e7a648).
FROM golang:1.24-bookworm AS build
ARG MINIO_VERSION=v0.0.0-20251015172955-9e49d5e7a648
# proxy.golang.org is unreachable from this network; goproxy.cn mirrors it, and go still
# verifies every module against Google's checksum database through the mirror's sumdb proxy.
ARG GOPROXY=https://goproxy.cn,direct
ARG GOSUMDB="sum.golang.org https://goproxy.cn/sumdb/sum.golang.org"
ENV CGO_ENABLED=0 GOPROXY=${GOPROXY} GOSUMDB=${GOSUMDB} GOTOOLCHAIN=auto
RUN go install -tags kqueue -trimpath -ldflags "-s -w" github.com/minio/minio@${MINIO_VERSION}

FROM alpine:3.21
RUN apk add --no-cache ca-certificates \
    && addgroup -S minio && adduser -S -G minio minio \
    && mkdir -p /data && chown minio:minio /data
COPY --from=build /go/bin/minio /usr/local/bin/minio
USER minio
VOLUME ["/data"]
EXPOSE 9000 9001
ENTRYPOINT ["minio"]
CMD ["server", "/data", "--console-address", ":9001"]
