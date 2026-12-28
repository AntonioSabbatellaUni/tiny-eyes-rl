# Freefall (MIT) on a virtual screen, for mock apps only: sandbox.patch lets it act with no person watching.
# Build: docker build -t tiny-eyes-freefall docker/freefall
FROM ubuntu:24.04 AS src
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends ca-certificates curl patch
ARG FREEFALL_SHA=9c899c04a16f013cac4e5ec325580dcf4c4253e4
COPY sandbox.patch /sandbox.patch
RUN mkdir /ff && curl -fsSL --retry 3 https://codeload.github.com/walidboulanouar/freefall/tar.gz/$FREEFALL_SHA \
    | tar xz --strip-components=1 -C /ff && patch -d /ff -p1 --fuzz=0 < /sandbox.patch

FROM src AS client
RUN apt-get install -y -qq --no-install-recommends build-essential pkg-config clang libclang-dev \
    libpipewire-0.3-dev libspa-0.2-dev libx11-dev libxcb1-dev libxkbcommon-dev libdbus-1-dev libssl-dev
RUN curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain 1.101.0 -q
RUN cd /ff/clients && . /root/.cargo/env && cargo build --release --locked -p freefall-linux

FROM ubuntu:24.04
RUN apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends \
    ca-certificates curl python3 python3-venv xvfb openbox xdotool at-spi2-core dbus dbus-x11 x11-utils \
    libpipewire-0.3-0t64 libxkbcommon0 libatomic1 fonts-dejavu-core fonts-noto-color-emoji procps \
    && useradd -m u && mkdir /shared && chown u:u /shared
COPY --from=src --chown=u:u /ff /home/u/ff
COPY --from=client --chown=u:u /ff/clients/target/release/freefall-linux /home/u/ff/clients/target/release/
RUN su u -c 'python3 -m venv ~/brain && ~/brain/bin/pip -q install --no-cache-dir -e ~/ff playwright==1.66.1' \
    && /home/u/brain/bin/playwright install-deps chromium && su u -c '~/brain/bin/playwright install chromium' \
    && rm -rf /var/lib/apt/lists/*
USER u
CMD ["sleep", "infinity"]
