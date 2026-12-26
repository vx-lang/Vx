/*
 * Times key generation, encapsulation and decapsulation of mlkem-native, for
 * benchmarks/pqc/run.sh. It prints the lines of benchmarks/pqc/ml_kem.vx, from
 * the same inputs. run.sh links it with libmlkem.a of mlkem-native, built with
 * its native backends or as C only. mlkem-native checks the keys in enc and
 * dec, as FIPS 203 says.
 *
 * Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
 * See LICENSE for license information.
 * SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
 */
/* For clock_gettime with -std=c99 on Linux. */
#define _POSIX_C_SOURCE 199309L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MIN_NS 500000000ull
#define WARM_UP 200
#define BATCH 50

static const char *INPUTS =
    "7f9c2ba4e88f827d616045507605853ed73b8093f6efbc88eb1a6eacfa66ef26"
    "3cb1eea988004b93103cfb0aeefd2a686e01fa4a58e8a3639ca8a1e3f9ae57e2"
    "35b8cc873c23dc62b8d260169afa2f75ab916a58d974918835d25e6a435085b2";

static const char *name = "mlkem-native";

/* The library calls this only from the functions that make their own random
 * bytes. */
int randombytes(uint8_t *out, size_t outlen);
int randombytes(uint8_t *out, size_t outlen) {
  (void)out;
  (void)outlen;
  fprintf(stderr, "randombytes: the benchmark gives every random byte\n");
  abort();
}

static uint64_t now_ns(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}

static void print_hex(const uint8_t *bytes, int n) {
  for (int i = 0; i < n; i++) {
    printf("%02x", bytes[i]);
  }
}

static void report(const char *set, const char *operation, uint64_t runs,
                   uint64_t ns) {
  printf("%s %s %s %llu %llu\n", name, set, operation, (unsigned long long)runs,
         (unsigned long long)ns);
}

/* Runs BODY until MIN_NS passed, after WARM_UP runs. BODY sets `out`. */
#define TIME(set, operation, BODY)                                             \
  do {                                                                         \
    uint8_t out = 0;                                                           \
    for (int i = 0; i < WARM_UP; i++) {                                        \
      BODY;                                                                    \
      sink ^= out;                                                             \
    }                                                                          \
    uint64_t start = now_ns(), runs = 0, ns = 0;                               \
    while (ns < MIN_NS) {                                                      \
      for (int i = 0; i < BATCH; i++) {                                        \
        BODY;                                                                  \
        sink ^= out;                                                           \
      }                                                                        \
      runs += BATCH;                                                           \
      ns = now_ns() - start;                                                   \
    }                                                                          \
    report(set, operation, runs, ns);                                          \
  } while (0)

#define DECLARE(P)                                                             \
  int PQCP_MLKEM_NATIVE_MLKEM##P##_keypair_derand(uint8_t *pk, uint8_t *sk,    \
                                                  const uint8_t *coins);       \
  int PQCP_MLKEM_NATIVE_MLKEM##P##_enc_derand(                                 \
      uint8_t *ct, uint8_t *ss, const uint8_t *pk, const uint8_t *coins);      \
  int PQCP_MLKEM_NATIVE_MLKEM##P##_dec(uint8_t *ss, const uint8_t *ct,         \
                                       const uint8_t *sk);

DECLARE(512)
DECLARE(768)
DECLARE(1024)

#define TIME_SET(P, PK, SK, CT)                                                \
  do {                                                                         \
    static uint8_t pk[PK], sk[SK], ct[CT], new_pk[PK], new_sk[SK], new_ct[CT]; \
    uint8_t key[32];                                                           \
    const char *set = "ML-KEM-" #P;                                            \
    if (PQCP_MLKEM_NATIVE_MLKEM##P##_keypair_derand(pk, sk, inputs) != 0 ||    \
        PQCP_MLKEM_NATIVE_MLKEM##P##_enc_derand(ct, key, pk, inputs + 64) !=   \
            0) {                                                               \
      abort();                                                                 \
    }                                                                          \
    printf("%s %s check ", name, set);                                         \
    print_hex(key, 32);                                                        \
    printf(" ");                                                               \
    print_hex(ct, 16);                                                         \
    printf("\n");                                                              \
    TIME(set, "keygen", {                                                      \
      if (PQCP_MLKEM_NATIVE_MLKEM##P##_keypair_derand(new_pk, new_sk,          \
                                                      inputs) != 0)            \
        abort();                                                               \
      out = new_pk[i % 32];                                                    \
    });                                                                        \
    TIME(set, "encaps", {                                                      \
      if (PQCP_MLKEM_NATIVE_MLKEM##P##_enc_derand(new_ct, key, pk,             \
                                                  inputs + 64) != 0)           \
        abort();                                                               \
      out = key[i % 32];                                                       \
    });                                                                        \
    TIME(set, "decaps", {                                                      \
      if (PQCP_MLKEM_NATIVE_MLKEM##P##_dec(key, ct, sk) != 0)                  \
        abort();                                                               \
      out = key[i % 32];                                                       \
    });                                                                        \
  } while (0)

int main(int argc, char **argv) {
  uint8_t inputs[96];
  uint8_t sink = 0;
  if (argc > 1) {
    name = argv[1];
  }
  for (int i = 0; i < 96; i++) {
    unsigned int byte;
    sscanf(INPUTS + 2 * i, "%2x", &byte);
    inputs[i] = (uint8_t)byte;
  }
  TIME_SET(512, 800, 1632, 768);
  TIME_SET(768, 1184, 2400, 1088);
  TIME_SET(1024, 1568, 3168, 1568);
  printf("%s sink %u\n", name, sink);
  return 0;
}
