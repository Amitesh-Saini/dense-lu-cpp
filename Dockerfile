FROM ubuntu:24.04

# Tools needed to download and compile the project
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      build-essential \
      ca-certificates \
      cmake \
      git \
 && rm -rf /var/lib/apt/lists/*

# Eigen 5.0.1: Ubuntu's package is 3.4.0, which is too old for bench_lu
RUN git clone --depth 1 --branch 5.0.1 https://gitlab.com/libeigen/eigen.git /tmp/eigen \
 && cmake -S /tmp/eigen -B /tmp/eigen-build \
      -DBUILD_TESTING=OFF -DEIGEN_BUILD_BLAS=OFF -DEIGEN_BUILD_LAPACK=OFF \
 && cmake --install /tmp/eigen-build \
 && rm -rf /tmp/eigen /tmp/eigen-build

WORKDIR /app

# Copied after the installs, so a code change doesn't reinstall them
COPY . .

RUN cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
 && cmake --build build --parallel 4

CMD ["ctest", "--test-dir", "build", "--output-on-failure"]