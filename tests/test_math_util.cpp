/**
 * @file test_math_util.cpp
 * @brief math_util の単体テスト（第25章 25.0.2 単体）
 */
#include <gtest/gtest.h>
#include "test_common.h"
#include "math_util.h"
#include <Eigen/Dense>
#include <array>

using namespace diffrast;
using namespace diffrast_test;

TEST(MathUtil, MultiplyM4M4_Identity)
{
  Float4x4 I = {};
  I[0] = I[5] = I[10] = I[15] = 1.f;
  Float4x4 out = {};
  multiply_m4_m4(out, I, I);
  for (int i = 0; i < 16; ++i)
    EXPECT_NEAR(out[i], (i % 5 == 0 ? 1.f : 0.f), kEps);
}

TEST(MathUtil, MultiplyM4V4)
{
  Float4x4 M = {};
  M[0] = 1.f;
  M[5] = 2.f;
  M[10] = 3.f;
  M[15] = 1.f;
  Float4 v = {1.f, 1.f, 1.f, 1.f};
  Float4 r = {};
  multiply_m4_v4(r, M, v);
  EXPECT_NEAR(r[0], 1.f, kEps);
  EXPECT_NEAR(r[1], 2.f, kEps);
  EXPECT_NEAR(r[2], 3.f, kEps);
  EXPECT_NEAR(r[3], 1.f, kEps);
}

TEST(MathUtil, ApplyMvp_Identity)
{
  Float4x4 I = {};
  I[0] = I[5] = I[10] = I[15] = 1.f;
  Float4 pos = {0.5f, -0.5f, 0.2f, 1.f};
  Float4 clip = {};
  apply_mvp(clip, pos, I);
  for (int i = 0; i < 4; ++i)
    EXPECT_NEAR(clip[i], pos[i], kEps);
}

TEST(MathUtil, NdcToScreen_LeftTop)
{
  Float2 ndc_left_top = {-1.f, 1.f};
  Float2 screen = {};
  ndc_to_screen(screen, ndc_left_top, 16, 16);
  EXPECT_NEAR(screen[0], -0.5f, kEps);
  EXPECT_NEAR(screen[1], 15.5f, kEps);
}

TEST(MathUtil, NdcToScreen_Center)
{
  Float2 ndc_center = {0.f, 0.f};
  Float2 screen = {};
  ndc_to_screen(screen, ndc_center, 16, 16);
  EXPECT_NEAR(screen[0], 7.5f, kEps);
  EXPECT_NEAR(screen[1], 7.5f, kEps);
}

TEST(MathUtil, Matrix4fToFloat)
{
  Eigen::Matrix4f E = Eigen::Matrix4f::Identity();
  E(0, 0) = 2.f;
  Float4x4 f16 = {};
  matrix4f_to_float(E, f16);
  EXPECT_NEAR(f16[0], 2.f, kEps);
  EXPECT_NEAR(f16[5], 1.f, kEps);
  EXPECT_NEAR(f16[10], 1.f, kEps);
  EXPECT_NEAR(f16[15], 1.f, kEps);
}
