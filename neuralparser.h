# ifndef __NEURALPARSER__H
# define __NEURALPARSER__H
# include <string>
# include <vector>
using namespace std;
typedef vector<double> Data;


struct Multiplier
{
	double	m;
	int	index;
};

struct Node
{
	double out;
	vector<Multiplier> mult;	
	double bias;
};

class NeuralParser
{
	private:
		int dimension;
        vector<Data> outputWeights;
        vector<vector<int>> active;
        void rebuildActive();
		vector<int> 	fixstatus;
		vector<Node> 	node;
		vector<double>	weight;
	public:
		NeuralParser(int Dimension);
		int	getDimension() const;
        int hiddenCount() const;
        bool evalOutputs(const Data &x, Data &y, Data *pre=nullptr) const;
        double outputL2() const;
        vector<Data> getOutputWeights() const { return outputWeights; }
        void preactivations(const Data &x, Data &z) const;
        double weightL2() const;
		void	makeVector(string str);
		void	getWeights(vector<double> &w);
		void	getFixStatus(vector<int> &status);	
		void	setWeights(vector<double> w);
		double	eval(const vector<double> &xpoint);
		double	eval(const double *xpoint);
		double  evalDeriv(vector<double> xpoint,int pos);
		double	evalDeriv2(vector<double> xpoint,int pos);
        double  evalDeriv3(vector<double> xpoint,int pos);
		void	getDeriv(vector<double> xpoint,vector<double> &g);
		void	getXDeriv(vector<double> xpoint,int pos,vector<double> &g);
		void	getX2Deriv(vector<double> xpoint,int pos,vector<double> &g);
        void	getX3Deriv(vector<double> xpoint,int pos,vector<double> &g);
		virtual double	valError();
		void	getMargins(Data &l,Data &r);
		string  print();
		~NeuralParser();
};
# endif
