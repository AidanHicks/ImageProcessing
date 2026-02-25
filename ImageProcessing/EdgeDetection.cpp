#include "EdgeDetection.h"

Mat BaseEdgeDetection(Mat& img, Mat& edgeImage, int timingBlocks, int timingsPerBlock) {
	cout << "Base Edge Detection begin...\n";
	vector<long> timings;

	for (int i = 0; i < timingBlocks; i++) {
		long blockTotalTime = 0;

		for (int j = 0; j < timingsPerBlock; j++) {
			auto algoStart = high_resolution_clock::now();

			for (int y = 0; y < img.rows - 1; y++) {
				for (int x = 0; x < img.cols - 1; x++) {

					int I00 = img.at<uchar>(y, x);
					int I01 = img.at<uchar>(y, x + 1);
					int I10 = img.at<uchar>(y + 1, x);
					int I11 = img.at<uchar>(y + 1, x + 1);

					int Gx = (I01 + I11) - (I00 + I10);
					int Gy = (I10 + I11) - (I00 + I01);

					int G = (int)sqrt((Gx * Gx) + (Gy * Gy));

					if (G > 255) G = 255;
					if (G < 0) G = 0;

					volatile int temp = G;

					edgeImage.at<uchar>(y, x) = G;
				}
			}
			auto algoEnd = high_resolution_clock::now();
			auto algoDuration = duration_cast<microseconds>(algoEnd - algoStart).count();
			blockTotalTime += algoDuration;
		}
		double blockAvg = blockTotalTime / (float)timingsPerBlock;
		timings.push_back(blockAvg);
		Helper::PrintCompletedBlock(i, timingsPerBlock, blockTotalTime);
	}
	Helper::SaveCSV(timings, "\\EdgeDetection\\BaseEdgeDetectionTimings");
	Helper::PrintAverageAcrossBlocks(timings, timingBlocks);
	return edgeImage;
}

Mat OpenMPEdgeDetection(Mat& img, Mat& edgeImage, int timingBlocks, int timingsPerBlock) {
	cout << "OpenMP Edge Detection begin...\n";
	vector<long> timings;

	for (int i = 0; i < timingBlocks; i++) {
		long blockTotalTime = 0;

		for (int j = 0; j < timingsPerBlock; j++) {
			auto algoStart = high_resolution_clock::now();

            #pragma omp parallel for 
			for (int y = 0; y < img.rows - 1; y++) {
				const uchar* rowPtr = img.ptr<uchar>(y);
				const uchar* nextRowPtr = img.ptr<uchar>(y + 1);
				uchar* outPtr = edgeImage.ptr<uchar>(y);

				for (int x = 0; x < img.cols - 1; x++) {

					int I00 = rowPtr[x];
					int I01 = rowPtr[x + 1];
					int I10 = nextRowPtr[x];
					int I11 = nextRowPtr[x + 1];

					int Gx = (I01 + I11) - (I00 + I10);
					int Gy = (I10 + I11) - (I00 + I01);

					int G = sqrt(Gx * Gx + Gy * Gy);

					if (G > 255) G = 255;
					if (G < 0) G = 0;

					volatile int temp = G;

					outPtr[x] = (uchar)G;
				}
			}
			auto algoEnd = high_resolution_clock::now();
			auto algoDuration = duration_cast<microseconds>(algoEnd - algoStart).count();
			blockTotalTime += algoDuration;
		}
		double blockAvg = blockTotalTime / (float)timingsPerBlock;
		timings.push_back(blockAvg);
		Helper::PrintCompletedBlock(i, timingsPerBlock, blockTotalTime);
	}
	Helper::SaveCSV(timings, "\\EdgeDetection\\OpenMPEdgeDetectionTimings");
	Helper::PrintAverageAcrossBlocks(timings, timingBlocks);
	return edgeImage;
}