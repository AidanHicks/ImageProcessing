#pragma once
#include "Helper.h"
#include <chrono>
#include <omp.h>
using namespace std;
using namespace cv;
using std::chrono::high_resolution_clock;
using std::chrono::microseconds;
using std::chrono::duration_cast;

Mat BaseEdgeDetection(Mat& img, Mat& edgeImage, int timingBlocks, int timingsPerBlock);
Mat OpenMPEdgeDetection(Mat& img, Mat& edgeImage, int timingBlocks, int timingsPerBlock);
