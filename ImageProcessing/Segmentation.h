#pragma once
#include "Helper.h"
#include<opencv2/opencv.hpp>
#include <omp.h>
#include <chrono>
using namespace std;
using namespace cv;
using std::chrono::high_resolution_clock;
using std::chrono::microseconds;
using std::chrono::duration_cast;
using namespace cv;

Mat BaseSegmentation(const Mat& edgeInput, int timingBlocks, int timingsPerBlock);
Mat OpenMPSegmentation(const Mat& edgeInput, int timingBlocks, int timingsPerBlock);