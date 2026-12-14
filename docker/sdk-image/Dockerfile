# Dockerfile for the platform SDK image.
#
# © 2024-2026 AO Kaspersky Lab
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

ARG KNP_IMAGE_VERSION=2.0.0
ARG TARGETPLATFORM

FROM kasperskydh/knp-base-image:${KNP_IMAGE_VERSION}

# Without it, arguments will not be visible.
ARG KNP_IMAGE_VERSION=2.0.0
ARG KNP_VERSION=2.0.0
ARG ALTAI_BACKEND_URL
ARG ALTAI_PACKAGE_VERSION
ARG ALTAI_PACKAGE_NAME
ARG TARGETPLATFORM

ENV KNP_VERSION=${KNP_VERSION}

WORKDIR /knp

RUN \
  apt-get update \
  && apt-get -y --no-install-recommends --show-progress install \
    python3-dev \
    python3-build \
    python3-mypy \
    python3-setuptools \
    python3-types-requests \
    python3-wheel \
    zsh \
  && apt-get -y --no-install-recommends upgrade \
  && apt-get clean \
  && /usr/local/libexec/gcc/$(gcc -dumpmachine)/$(gcc -dumpversion)/install-tools/mkheaders \
  && chsh -s $(which zsh) \
  && sh -c "$(curl -fsSL https://raw.githubusercontent.com/ohmyzsh/ohmyzsh/master/tools/install.sh)" \
  && cd /knp

COPY NOTICE.txt .
COPY *${KNP_VERSION}*.deb /knp/

RUN wget -P /knp \
  ${ALTAI_BACKEND_URL}/${ALTAI_PACKAGE_VERSION}/${ALTAI_PACKAGE_NAME}_${ALTAI_PACKAGE_VERSION}_release_${TARGETPLATFORM}.deb \
  ${ALTAI_BACKEND_URL}/${ALTAI_PACKAGE_VERSION}/${ALTAI_PACKAGE_NAME}-dev_${ALTAI_PACKAGE_VERSION}_release_${TARGETPLATFORM}.deb

RUN DEBIAN_FRONTEND=noninteractive dpkg -i \
  /knp/knp-cpp-framework_${KNP_VERSION}_${TARGETPLATFORM}.deb /knp/knp-cpp-framework-dev_${KNP_VERSION}_${TARGETPLATFORM}.deb \
  /knp/knp-documentation_${KNP_VERSION}_all.deb knp-examples_${KNP_VERSION}_${TARGETPLATFORM}.deb \
  /knp/knp-cpu-single-threaded-backend_${KNP_VERSION}_${TARGETPLATFORM}.deb /knp/knp-cpu-single-threaded-backend-dev_${KNP_VERSION}_${TARGETPLATFORM}.deb \
  /knp/knp-cpu-multi-threaded-backend_${KNP_VERSION}_${TARGETPLATFORM}.deb /knp/knp-cpu-multi-threaded-backend-dev_${KNP_VERSION}_${TARGETPLATFORM}.deb \
  /knp/knp-examples_${KNP_VERSION}_${TARGETPLATFORM}.deb \
  /knp/knp-python3-framework_${KNP_VERSION}_${TARGETPLATFORM}.deb \
  /knp/${ALTAI_PACKAGE_NAME}_${ALTAI_PACKAGE_VERSION}_release_${TARGETPLATFORM}.deb \
  /knp/${ALTAI_PACKAGE_NAME}-dev_${ALTAI_PACKAGE_VERSION}_release_${TARGETPLATFORM}.deb
