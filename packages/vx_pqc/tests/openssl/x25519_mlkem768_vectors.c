// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Writes test vectors of X25519MLKEM768 (RFC 10024) as the text records that
// tests/frontend/pass/packages/vx_pqc_hybrid.vx reads. RFC 10024 has no test
// vectors, so this program makes them with OpenSSL 3.5 or later, which
// implements the hybrid.
//
//   cc x25519_mlkem768_vectors.c -I<openssl>/include -L<openssl>/lib -lcrypto
//   -o vectors
//   ./vectors > x25519_mlkem768.txt
//
// For each vector, the program hashes a label into the ML-KEM seeds d and z,
// the X25519 scalar a of the client, the ML-KEM message m and the X25519 scalar
// b of the server. Vector 1 uses the scalars of Alice and Bob from section 6.1
// of RFC 7748 for a and b instead. Then it builds the values of RFC 10024 from
// plain ML-KEM-768 and X25519, with the ML-KEM part first:
//
//   client share  = ek || X25519(a, 9)        1184 + 32 bytes
//   server share  = c || X25519(b, 9)         1088 + 32 bytes, where (K, c) =
//   Encaps(ek, m) shared secret = K || X25519(b, X25519(a, 9))   32 + 32 bytes
//
// It checks these against the X25519MLKEM768 of OpenSSL, and stops on a
// difference:
// - The public key of the hybrid key (dk || a) is the client share.
// - The hybrid decapsulation of the server share gives the shared secret.
// - A hybrid encapsulation of OpenSSL to the client share gives a secret that
// plain ML-KEM and
//   X25519 decapsulate in the same order.
//
// Each record is one line. Bytes are hex:
//
//   V <number> <d> <z> <a> <m> <b> <client share> <server share> <shared
//   secret>
#include <openssl/core_names.h>
#include <openssl/err.h>
#include <openssl/evp.h>
#include <openssl/params.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
  EK = 1184,
  DK = 2400,
  CT = 1088,
  X = 32,
  CLIENT = EK + X,
  SERVER = CT + X,
  SECRET = 64
};

static const char *ALICE =
    "77076d0a7318a57d3c16c17251b26645df4c2f87ebc0992ab177fba51db92c2a";
static const char *BOB =
    "5dab087e624a8a4b79e17f8b83800ee66f3bb1292618b6fd1c2f8b27ff88e0eb";

static void fail(const char *what) {
  fprintf(stderr, "x25519_mlkem768_vectors: %s\n", what);
  ERR_print_errors_fp(stderr);
  exit(1);
}

static void from_hex(const char *h, unsigned char *out, size_t n) {
  for (size_t i = 0; i < n; i++) {
    unsigned v;
    if (sscanf(h + 2 * i, "%2x", &v) != 1)
      fail("bad hex");
    out[i] = (unsigned char)v;
  }
}

static void put_hex(const unsigned char *b, size_t n) {
  putchar(' ');
  for (size_t i = 0; i < n; i++)
    printf("%02x", b[i]);
}

// The first n bytes of SHA-512 of "vx_pqc X25519MLKEM768 vector <number>:
// <label>".
static void derive(int number, const char *label, unsigned char *out,
                   size_t n) {
  char text[128];
  unsigned char md[64];
  unsigned int md_len = 0;
  snprintf(text, sizeof text, "vx_pqc X25519MLKEM768 vector %d: %s", number,
           label);
  if (!EVP_Digest(text, strlen(text), md, &md_len, EVP_sha512(), NULL))
    fail("SHA-512");
  memcpy(out, md, n);
}

static EVP_PKEY *from_params(const char *name, int selection,
                             OSSL_PARAM *params) {
  EVP_PKEY_CTX *ctx = EVP_PKEY_CTX_new_from_name(NULL, name, NULL);
  EVP_PKEY *key = NULL;
  if (!ctx || EVP_PKEY_fromdata_init(ctx) <= 0 ||
      EVP_PKEY_fromdata(ctx, &key, selection, params) <= 0)
    fail(name);
  EVP_PKEY_CTX_free(ctx);
  return key;
}

// X25519(scalar, u).
static void x25519(const unsigned char scalar[X], const unsigned char u[X],
                   unsigned char out[X]) {
  EVP_PKEY *own =
      EVP_PKEY_new_raw_private_key(EVP_PKEY_X25519, NULL, scalar, X);
  EVP_PKEY *peer = EVP_PKEY_new_raw_public_key(EVP_PKEY_X25519, NULL, u, X);
  EVP_PKEY_CTX *ctx = EVP_PKEY_CTX_new(own, NULL);
  size_t len = X;
  if (!own || !peer || !ctx || EVP_PKEY_derive_init(ctx) <= 0 ||
      EVP_PKEY_derive_set_peer(ctx, peer) <= 0 ||
      EVP_PKEY_derive(ctx, out, &len) <= 0 || len != X)
    fail("X25519");
  EVP_PKEY_CTX_free(ctx);
  EVP_PKEY_free(peer);
  EVP_PKEY_free(own);
}

static void x25519_public(const unsigned char scalar[X], unsigned char out[X]) {
  EVP_PKEY *own =
      EVP_PKEY_new_raw_private_key(EVP_PKEY_X25519, NULL, scalar, X);
  size_t len = X;
  if (!own || !EVP_PKEY_get_raw_public_key(own, out, &len) || len != X)
    fail("X25519 public key");
  EVP_PKEY_free(own);
}

static void vector(int number) {
  unsigned char seeds[64], a[X], m[32], b[X];
  derive(number, "seeds d and z", seeds, 64);
  derive(number, "message m", m, 32);
  if (number == 1) {
    from_hex(ALICE, a, X);
    from_hex(BOB, b, X);
  } else {
    derive(number, "client scalar a", a, X);
    derive(number, "server scalar b", b, X);
  }

  // The ML-KEM-768 key pair of the seeds.
  OSSL_PARAM seed_params[] = {
      OSSL_PARAM_construct_octet_string(OSSL_PKEY_PARAM_ML_KEM_SEED, seeds, 64),
      OSSL_PARAM_construct_end()};
  EVP_PKEY *ml_kem = from_params("ML-KEM-768", EVP_PKEY_KEYPAIR, seed_params);
  unsigned char ek[EK], dk[DK];
  size_t ek_len = EK, dk_len = DK;
  if (!EVP_PKEY_get_raw_public_key(ml_kem, ek, &ek_len) || ek_len != EK ||
      !EVP_PKEY_get_raw_private_key(ml_kem, dk, &dk_len) || dk_len != DK)
    fail("ML-KEM-768 key pair");

  // The values of RFC 10024, from plain ML-KEM-768 and X25519.
  unsigned char client[CLIENT], server[SERVER], secret[SECRET], a_public[X];
  x25519_public(a, a_public);
  memcpy(client, ek, EK);
  memcpy(client + EK, a_public, X);

  OSSL_PARAM ikme[] = {
      OSSL_PARAM_construct_octet_string(OSSL_KEM_PARAM_IKME, m, 32),
      OSSL_PARAM_construct_end()};
  EVP_PKEY_CTX *encaps = EVP_PKEY_CTX_new_from_pkey(NULL, ml_kem, NULL);
  size_t ct_len = CT, k_len = 32;
  if (!encaps || EVP_PKEY_encapsulate_init(encaps, ikme) <= 0 ||
      EVP_PKEY_encapsulate(encaps, server, &ct_len, secret, &k_len) <= 0 ||
      ct_len != CT || k_len != 32)
    fail("ML-KEM-768 encapsulation with m");
  x25519_public(b, server + CT);
  x25519(b, a_public, secret + 32);

  // The hybrid of OpenSSL, with the private key dk || a.
  unsigned char priv[DK + X];
  memcpy(priv, dk, DK);
  memcpy(priv + DK, a, X);
  OSSL_PARAM priv_params[] = {OSSL_PARAM_construct_octet_string(
                                  OSSL_PKEY_PARAM_PRIV_KEY, priv, sizeof priv),
                              OSSL_PARAM_construct_end()};
  EVP_PKEY *hybrid =
      from_params("X25519MLKEM768", EVP_PKEY_KEYPAIR, priv_params);

  unsigned char share[CLIENT + 1];
  size_t share_len = 0;
  if (!EVP_PKEY_get_octet_string_param(hybrid,
                                       OSSL_PKEY_PARAM_ENCODED_PUBLIC_KEY,
                                       share, sizeof share, &share_len) ||
      share_len != CLIENT || memcmp(share, client, CLIENT) != 0)
    fail("the public key of the OpenSSL hybrid is not ek || X25519(a, 9)");

  unsigned char back[SECRET];
  size_t back_len = SECRET;
  EVP_PKEY_CTX *decaps = EVP_PKEY_CTX_new_from_pkey(NULL, hybrid, NULL);
  if (!decaps || EVP_PKEY_decapsulate_init(decaps, NULL) <= 0 ||
      EVP_PKEY_decapsulate(decaps, back, &back_len, server, SERVER) <= 0 ||
      back_len != SECRET || memcmp(back, secret, SECRET) != 0)
    fail("the OpenSSL hybrid decapsulates the server share to another secret");

  // A random encapsulation of the OpenSSL hybrid, taken apart with plain ML-KEM
  // and X25519.
  unsigned char other[SERVER], other_secret[SECRET], parts[SECRET];
  size_t other_len = SERVER, other_secret_len = SECRET, parts_len = 32;
  EVP_PKEY_CTX *random_encaps = EVP_PKEY_CTX_new_from_pkey(NULL, hybrid, NULL);
  EVP_PKEY_CTX *plain_decaps = EVP_PKEY_CTX_new_from_pkey(NULL, ml_kem, NULL);
  if (!random_encaps || EVP_PKEY_encapsulate_init(random_encaps, NULL) <= 0 ||
      EVP_PKEY_encapsulate(random_encaps, other, &other_len, other_secret,
                           &other_secret_len) <= 0 ||
      other_len != SERVER || other_secret_len != SECRET || !plain_decaps ||
      EVP_PKEY_decapsulate_init(plain_decaps, NULL) <= 0 ||
      EVP_PKEY_decapsulate(plain_decaps, parts, &parts_len, other, CT) <= 0 ||
      parts_len != 32)
    fail("a random encapsulation of the OpenSSL hybrid");
  x25519(a, other + CT, parts + 32);
  if (memcmp(parts, other_secret, SECRET) != 0)
    fail("the OpenSSL hybrid joins its secrets in another order");

  printf("V %d", number);
  put_hex(seeds, 32);
  put_hex(seeds + 32, 32);
  put_hex(a, X);
  put_hex(m, 32);
  put_hex(b, X);
  put_hex(client, CLIENT);
  put_hex(server, SERVER);
  put_hex(secret, SECRET);
  putchar('\n');

  EVP_PKEY_CTX_free(plain_decaps);
  EVP_PKEY_CTX_free(random_encaps);
  EVP_PKEY_CTX_free(decaps);
  EVP_PKEY_CTX_free(encaps);
  EVP_PKEY_free(hybrid);
  EVP_PKEY_free(ml_kem);
}

int main(void) {
  for (int number = 1; number <= 4; number++)
    vector(number);
  return 0;
}
