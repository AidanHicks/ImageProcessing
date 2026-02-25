#include "Helper.h"

class Helper {

public:

	static void SaveCSV(const vector<long>& durations, string fileName) {
		ofstream file("C:\\Users\\MESH USER\\Desktop\\Projects\\ImageProcessing\\TimingData" + fileName + ".csv");
		if (!file.is_open()) return;

		for (size_t i = 0; i < durations.size(); i++) {
			file << i << "," << durations[i] << "\n";
		}
		file.close();
	}

	static Mat LoadImageGrayscale(string filePath) {
		Mat img = imread(filePath, IMREAD_GRAYSCALE);
		return img;
	}

	static Mat LoadImageColor(string filePath) {
		Mat img = imread(filePath);
		return img;
	}

	static Mat LoadEdgeImage(Mat baseImage) {
		Mat edgeImage = Mat::zeros(baseImage.size(), CV_8UC1);
		return edgeImage;
	}

	static Mat LoadSegImage(Mat baseImage) {
		Mat edgeImage = Mat::zeros(baseImage.size(), CV_8UC3);
		return edgeImage;
	}

	static void DisplayImage(string imgName, Mat img) {
		imshow(imgName, img);
	}

	static void PrintAverageAcrossBlocks(vector<long> timings, int numBlocks) {
		long total = 0;
		for (int t : timings) {
			total += t;
		}
		long average = total / numBlocks;

		cout << numBlocks << " blocks executed. Average execution time accross all blocks: " << average << " microseconds.\n";
	}

	static void PrintCompletedBlock(int blockNum, int timingsPerBlock, int blockTime) {
		cout << "Completed block " << blockNum << ". Total time for " << timingsPerBlock << " executions: " << blockTime << " microseconds.\n";
	}
};