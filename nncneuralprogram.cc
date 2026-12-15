# include <nncneuralprogram.h>
# include <math.h>
# include <get_options.h>
# include <algorithm>
# include <limits>
# include <QFile>
# include <QTextStream>
NNCNeuralProgram::NNCNeuralProgram(int Dimension,QString TrainFile,QString TestFile):
	NeuralProgram(Dimension)
{

	isvalidation=0;
    char cfile1[1024],cfile2[1024];
    strcpy(cfile1,TrainFile.toStdString().c_str());
    strcpy(cfile2,TestFile.toStdString().c_str());
	if(TrainFile!=NULL)
	{
        FILE *fp=fopen(cfile1,"r");
		if(!fp)  exit(EXIT_FAILURE);
		int d;
		fscanf(fp,"%d",&dimension);
		xtemp=new double[dimension];
		int tcount;
		fscanf(fp,"%d",&tcount);
		if(tcount<=0) {fclose(fp); return ;}
		train_xpoint.resize(tcount);
		train_ypoint.resize(tcount);
		xmax.resize(dimension);
		xmin.resize(dimension);
		for(int i=0;i<tcount;i++)
		{
			train_xpoint[i].resize(dimension);
			for(int j=0;j<dimension;j++) 
			{
				fscanf(fp,"%lf",&train_xpoint[i][j]);	
				if(i==0 || train_xpoint[i][j]>xmax[j]) xmax[j]=train_xpoint[i][j];
				if(i==0 || train_xpoint[i][j]<xmin[j]) xmin[j]=train_xpoint[i][j];
			}
			fscanf(fp,"%lf",&train_ypoint[i]);
		}

        // Class labels must be learned from training data only.
        categ.clear();
        for(size_t i=0;i<train_ypoint.size();++i) {
            bool found=false;
            for(size_t j=0;j<categ.size();++j)
                if(fabs(categ[j]-train_ypoint[i])<1e-7) {found=true;break;}
            if(!found) categ.push_back(train_ypoint[i]);
        }
		fclose(fp);
	}
    if(TestFile!="")
	{
        FILE *fp=fopen(cfile2,"r");
		if(!fp) return;
		int d;
		fscanf(fp,"%d",&d);
		if(d!=dimension) {fclose(fp); return ;}
		int tcount;
		fscanf(fp,"%d",&tcount);
		if(tcount<=0) {fclose(fp); return ;}
		test_xpoint.resize(tcount);
		test_ypoint.resize(tcount);
		for(int i=0;i<tcount;i++)
		{
			test_xpoint[i].resize(dimension);
			for(int j=0;j<dimension;j++)
				fscanf(fp,"%lf",&test_xpoint[i][j]);
			fscanf(fp,"%lf",&test_ypoint[i]);

		}
		fclose(fp);
	}
	if(output_mode=="onehot" && categ.size()<2) { fprintf(stderr,"onehot requires at least two training classes\n"); exit(1); }
    delete program; delete neuralparser;
    program=new SigProgram(dimension,output_mode=="onehot"?categ.size():1,
        grammar_weights=="bounded"?grammar_hidden_bound:0,
        grammar_weights=="bounded"?grammar_output_bound:0,
        grammar_weights=="bounded"?grammar_bias_bound:0,grammar_decimals);
	setStartSymbol(program->getStartSymbol());
	neuralparser=new NeuralParser(dimension);

}

static void mymap(Data x,Data &x1)
{
	for(int i=0;i<x.size();i++)
		x1[i]=x[i];
}


void	NNCNeuralProgram::getDeriv(Data &g)
{
	for(int i=0;i<g.size();i++) g[i]=0.0;
	Data tempg;
	tempg.resize(g.size());
	int start=0;
	int end=train_ypoint.size();
	if(isvalidation) end=4*train_ypoint.size()/5;
	for(int i=start;i<end;i++)
	{
		double v=neuralparser->eval(train_xpoint[i])-train_ypoint[i];
		neuralparser->getDeriv(train_xpoint[i],tempg);
		for(int j=0;j<g.size();j++) g[j]+=2.0*v*tempg[j];
	}
}

double	NNCNeuralProgram::getTestError()
{
    if(output_mode=="onehot") return onehotError(true);
	double value=0.0;
    double *xx=new double[dimension];

	for(int i=0;i<test_ypoint.size();i++)
	{
        	for(int j=0;j<dimension;j++) xx[j]=test_xpoint[i][j];
		if(program!=NULL)
		{
        	double v=neuralparser->eval(xx)-test_ypoint[i];
		value=value+v*v;
		}
	}
	delete[] xx;
	return value;
}

int	NNCNeuralProgram::getTrainSize() const
{
	return train_ypoint.size();
}

int	NNCNeuralProgram::getTestSize() const
{
	return test_ypoint.size();
}


double	NNCNeuralProgram::getTrainError()
{
    if(output_mode=="onehot") return onehotError(false);
	double value=0.0;
	Data xx;
	xx.resize(dimension);

	int start=0;
	int end=train_ypoint.size();
	if(isvalidation)
	{		
		start=0;
		end=4*train_ypoint.size()/5;
	}
	for(int i=start;i<end;i++)
	{
		double v=neuralparser->eval(train_xpoint[i]);
        if(program->EvalError() || std::isnan(v) || std::isinf(v))
		{
			return 1e+8;
		}
		v=(v-train_ypoint[i]);
		value=value+v*v;
	}
    return value;
}

int NNCNeuralProgram::predict(const Data &x) {
    if(output_mode=="onehot") { Data y; if(!neuralparser->evalOutputs(x,y) || y.size()!=categ.size()) return -1; return std::max_element(y.begin(),y.end())-y.begin(); }
    double v=neuralparser->eval(x); if(!std::isfinite(v)) return -1;
    int g=0; for(size_t j=1;j<categ.size();++j) if(fabs(v-categ[j])<fabs(v-categ[g])) g=j; return g;
}
double NNCNeuralProgram::onehotError(bool test) {
    const auto &xs=test?test_xpoint:train_xpoint; const auto &ys=test?test_ypoint:train_ypoint;
    size_t n=(!test && isvalidation)?4*xs.size()/5:xs.size(); double e=0; Data y;
    for(size_t i=0;i<n;++i) { if(!neuralparser->evalOutputs(xs[i],y)||y.size()!=categ.size()) return 1e8;
        bool known=false; for(size_t k=0;k<y.size();++k) { bool t=fabs(ys[i]-categ[k])<1e-7; known|=t; double d=y[k]-double(t); e+=d*d; } if(!known) return 1e8; }
    return std::isfinite(e)?e:1e8;
}
static double classScore(const vector<double>& tp,const vector<double>& actual,const vector<double>& predicted,double correct,double total) {
    const int n=tp.size();
    double macroRecall=0, macroF1=0, weightedF1=0, logRecall=0;
    int present=0;
    for(int j=0;j<n;j++) {
        if(actual[j]==0) continue;
        present++;
        const double recall=tp[j]/actual[j];
        const double precision=predicted[j]>0 ? tp[j]/predicted[j] : 0.0;
        const double f1=precision+recall>0 ? 2*precision*recall/(precision+recall) : 0.0;
        macroRecall+=recall; macroF1+=f1;
        weightedF1+=actual[j]*f1/total;
        if(recall==0) logRecall=-std::numeric_limits<double>::infinity();
        else if(std::isfinite(logRecall)) logRecall+=log(recall);
    }
    macroRecall/=present; macroF1/=present;
    if(fitness_metric=="error") return correct/total-1.0;
    if(fitness_metric=="balanced_error") return macroRecall-1.0;
    if(fitness_metric=="macro_recall") return macroRecall;
    if(fitness_metric=="macro_f1") return macroF1;
    if(fitness_metric=="weighted_f1") return weightedF1;
    if(fitness_metric=="gmean") return std::isfinite(logRecall) ? exp(logRecall/present) : 0.0;
    if(fitness_metric=="mcc") {
        double sumPT=0, sumP2=0, sumT2=0;
        for(int j=0;j<n;j++) {
            sumPT+=predicted[j]*actual[j];
            sumP2+=predicted[j]*predicted[j];
            sumT2+=actual[j]*actual[j];
        }
        double den=sqrt((total*total-sumP2)*(total*total-sumT2));
        return den>0 ? (correct*total-sumPT)/den : 0.0;
    }
    return -1e+8;
}
double NNCNeuralProgram::getClassificationFitness()
{
    const int n=(int)categ.size();
    if(n<2 || train_ypoint.empty()) return -1e+8;
    std::vector<double> tp(n,0.0), actual(n,0.0), predicted(n,0.0);
    double correct=0.0, total=0.0;
    const int end=isvalidation ? 4*(int)train_ypoint.size()/5 : (int)train_ypoint.size();
    for(int i=0;i<end;i++) {
        int truth=-1, guess=predict(train_xpoint[i]);
        if(guess<0) return -1e8;
        for(int j=0;j<n;++j) if(fabs(train_ypoint[i]-categ[j])<1e-7) truth=j;
        if(truth<0) return -1e+8;
        actual[truth]++; predicted[guess]++; total++;
        if(truth==guess) {tp[truth]++;correct++;}
    }
    if(total==0) return -1e+8;
    return classScore(tp,actual,predicted,correct,total);
}

void NNCNeuralProgram::printClassificationMetrics(vector<int> &genome, bool test)
{
    const vector<Data> &xs = test ? test_xpoint : train_xpoint;
    const Data &ys = test ? test_ypoint : train_ypoint;
    const char *prefix = test ? "TEST" : "TRAIN";
    if(xs.empty() || categ.empty()) {
        printf("%s METRICS unavailable (empty dataset or classes)\n", prefix);
        return;
    }
    string expression;
    if(!getElements(genome, expression)) {
        printf("%s METRICS unavailable (invalid genome)\n", prefix);
        return;
    }
    if(output_mode=="onehot") neuralparser->makeVector(expression); else program->Parse(expression);
    const int n=(int)categ.size();
    vector<double> tp(n,0), actual(n,0), predicted(n,0);
    std::vector<std::vector<int>> confusion(n,std::vector<int>(n,0));
    double correct=0, invalid=0;
    for(size_t i=0;i<ys.size();++i) {
        int truth=-1;
        for(int j=0;j<n;++j) if(fabs(ys[i]-categ[j])<1e-7) {truth=j;break;}
        if(truth<0) {++invalid;continue;}
        actual[truth]++;
        int guess=-1;
        if(output_mode=="onehot") guess=predict(xs[i]);
        else { double v=program->Eval(xs[i].data()); if(std::isfinite(v) && !program->EvalError()) { guess=0; for(int j=1;j<n;++j) if(fabs(v-categ[j])<fabs(v-categ[guess])) guess=j; } }
        if(guess<0) {++invalid;continue;}
        predicted[guess]++;
        confusion[truth][guess]++;
        if(guess==truth) {tp[truth]++;correct++;}
    }
    double recallSum=0, precisionSum=0, weightedRecall=0, weightedPrecision=0, f1Sum=0, weightedF1=0, logRecall=0;
    int present=0; bool zeroRecall=false;
    for(int j=0;j<n;++j) {
        if(actual[j]==0) continue;
        ++present;
        double recall=tp[j]/actual[j];
        double precision=predicted[j]>0 ? tp[j]/predicted[j] : 0;
        double f1=precision+recall>0 ? 2*precision*recall/(precision+recall) : 0;
        recallSum+=recall;precisionSum+=precision;f1Sum+=f1;
        weightedPrecision+=actual[j]*precision/ys.size();
        weightedRecall+=actual[j]*recall/ys.size();
        weightedF1+=actual[j]*f1/ys.size();
        if(recall<=0) zeroRecall=true; else logRecall+=log(recall);
    }
    if(!present) {printf("%s METRICS unavailable (no known labels)\n",prefix);return;}
    double sumPT=0,sumP2=0,sumT2=0;
    for(int j=0;j<n;++j) {
        sumPT+=predicted[j]*actual[j];
        sumP2+=predicted[j]*predicted[j];
        sumT2+=actual[j]*actual[j];
    }
    const double total=(double)ys.size();
    const double den=sqrt(std::max(0.0,(total*total-sumP2)*(total*total-sumT2)));
    const double mcc=den>0 ? (correct*total-sumPT)/den : 0;
    printf("%s CLASS ERROR = %.6f%%\n",prefix,100*(1-correct/total));
    printf("%s ACCURACY = %.10f\n",prefix,correct/total);
    printf("%s BALANCED ACC = %.10f\n",prefix,recallSum/present);
    printf("%s MACRO PRECISION = %.10f\n",prefix,precisionSum/present);
    printf("%s WEIGHTED PRECISION = %.10f\n",prefix,weightedPrecision);
    printf("%s MACRO RECALL = %.10f\n",prefix,recallSum/present);
    printf("%s WEIGHTED RECALL = %.10f\n",prefix,weightedRecall);
    printf("%s MACRO F1 = %.10f\n",prefix,f1Sum/present);
    printf("%s WEIGHTED F1 = %.10f\n",prefix,weightedF1);
    printf("%s GMEAN = %.10f\n",prefix,zeroRecall ? 0 : exp(logRecall/present));
    printf("%s MCC = %.10f\n",prefix,mcc);
    if(invalid) printf("%s INVALID/UNKNOWN = %.0f\n",prefix,invalid);
    printf("%s CONFUSION MATRIX (rows=actual, columns=predicted):\n",prefix);
    printf("%s LABELS:",prefix);
    for(int j=0;j<n;++j) printf(" %.10g",categ[j]);
    printf("\n");
    for(int j=0;j<n;++j) {
        printf("%s CM %.10g:",prefix,categ[j]);
        for(int k=0;k<n;++k) printf(" %d",confusion[j][k]);
        printf("\n");
    }
}

double	NNCNeuralProgram::getClassTestError(vector<int> &genome)
{
	double value=0.0;
	string str;
	if(!getElements(genome,str)) return -1e+8;
	if(output_mode=="onehot") { neuralparser->makeVector(str); for(size_t i=0;i<test_ypoint.size();++i) { int g=predict(test_xpoint[i]); value+=(g<0 || fabs(categ[g]-test_ypoint[i])>1e-7); } return 100*value/test_ypoint.size(); }
	program->Parse(str);
	double *xx=new double[train_xpoint[0].size()];

	for(int i=0;i<test_ypoint.size();i++)
	{
		for(int j=0;j<test_xpoint[i].size();j++) xx[j]=test_xpoint[i][j];
		double v=program->Eval(xx);
        if(program->EvalError() || std::isnan(v) || std::isinf(v))
		{
			value+=1.0;
			continue;
		}
		
		double minValue=1e+10;
		int index=-1;
		for(int j=0;j<categ.size();j++)
		{
			if(fabs(categ[j]-v)<minValue)
			{
				minValue=fabs(categ[j]-v);
				index = j;
			}
		}
		if(index<0) {value+=1.0;continue;}
		double myclass=categ[index];
		value+=fabs(test_ypoint[i]-myclass)>1e-5;
	}

	delete[] xx;
	return value*100.0/test_ypoint.size();
}

void     NNCNeuralProgram::printOutput(QString filename)
{
    QFile fp(filename);
    if(!fp.open(QIODevice::WriteOnly |QIODevice::Text)) return;
    QTextStream st(&fp);
    double *xx=new double[train_xpoint[0].size()];
    for(int i=0;i<test_ypoint.size();i++)
    {
        for(int j=0;j<dimension;j++) st<<test_xpoint[i][j]<<" ";
        for(int j=0;j<test_xpoint[i].size();j++) xx[j]=test_xpoint[i][j];
        int g=output_mode=="onehot"?predict(test_xpoint[i]):-1;
        double v=output_mode=="onehot"?(g<0?std::numeric_limits<double>::quiet_NaN():categ[g]):program->Eval(xx);
        st<<test_ypoint[i]<<" "<<v<<endl;
    }
    delete[] xx;
    fp.close();
}

NNCNeuralProgram::~NNCNeuralProgram()
{
	delete[] xtemp;
}

#include <random>
#include <numeric>
double NNCNeuralProgram::saturationPenalty(bool test, double *percent, int *selected) {
    const auto &xs=test?test_xpoint:train_xpoint;
    const size_t n=(!test && isvalidation)?4*xs.size()/5:xs.size();
    const int h=neuralparser->hiddenCount();
    if(!n || !h) { if(percent) *percent=-1; if(selected) *selected=0; return std::numeric_limits<double>::infinity(); }
    vector<int> mask(h,1);
    if(saturation_method=="selective") {
        vector<int> order(h); std::iota(order.begin(),order.end(),0);
        std::mt19937 rng(static_cast<unsigned>(random_seed)^0x9e3779b9u);
        std::shuffle(order.begin(),order.end(),rng);
        std::fill(mask.begin(),mask.end(),0);
        for(int j=0;j<std::lround(saturation_ratio*h);++j) mask[order[j]]=1;
    }
    if(selected) *selected=std::accumulate(mask.begin(),mask.end(),0);
    double sum=0,count=0; Data z;
    for(size_t i=0;i<n;++i) {
        neuralparser->preactivations(xs[i],z);
        for(int j=0;j<h;++j) {
            if(!std::isfinite(z[j])) return std::numeric_limits<double>::infinity();
            double e=std::max(0.0,std::abs(z[j])-saturation_f);
            count+=(e>0); if(mask[j]) sum+=e*e;
        }
    }
    double denom=double(n)*h;
    if(percent) *percent=100*count/denom;
    return sum/denom;
}
double NNCNeuralProgram::regularizedFitness(double base) {
    if(!std::isfinite(base) || base<=-1e8) return -1e8;
    double cost=0;
    if(saturation_method!="none" && saturation_lambda>0) cost+=saturation_lambda*saturationPenalty();
    if(l2_alpha>0) cost+=l2_alpha*neuralparser->weightL2();
    if(l2_output_alpha>0) cost+=l2_output_alpha*neuralparser->outputL2();
    double f=base-cost;
    return std::isfinite(f)?std::max(-1e8,f):-1e8;
}
void NNCNeuralProgram::printSaturationMetrics() {
    printf("OUTPUT L2 RAW = %.10g\n",neuralparser->outputL2());
    double tr=-1,te=-1; int selected=0;
    double p=saturationPenalty(false,&tr,&selected); saturationPenalty(true,&te);
    printf("HIDDEN NODES = %d\nTRAIN SATURATION (%%) = %.10g\nTEST SATURATION (%%) = %.10g\nDSP RAW = %.10g\nL2 RAW = %.10g\nSELECTED NODES = %d\n",neuralparser->hiddenCount(),tr,te,p,neuralparser->weightL2(),saturation_method=="none"?0:selected);
}

const vector<int>& NNCNeuralProgram::maskFor(int h) {
    auto it=masks.find(h); if(it!=masks.end()) return it->second;
    vector<int> mask(h,1);
    if(saturation_method=="selective") {
        vector<int> order(h); std::iota(order.begin(),order.end(),0);
        std::mt19937 rng(static_cast<unsigned>(random_seed)^0x9e3779b9u);
        std::shuffle(order.begin(),order.end(),rng); std::fill(mask.begin(),mask.end(),0);
        for(int j=0;j<std::lround(saturation_ratio*h);++j) mask[order[j]]=1;
    }
    return masks.emplace(h,std::move(mask)).first->second;
}
double NNCNeuralProgram::phenotypeFitness(const std::string &str) {
    if(!fitness_cache) return evaluateFitness();
    const std::string key=std::to_string(isvalidation)+":"+str;
    auto it=fitnessMemo.find(key); if(it!=fitnessMemo.end()) return it->second;
    double f=evaluateFitness();
    if(fitnessMemo.size()>=50000) fitnessMemo.clear();
    fitnessMemo.emplace(key,f); return f;
}
double NNCNeuralProgram::evaluateFitness() {
    const size_t n=isvalidation?4*train_xpoint.size()/5:train_xpoint.size();
    if(!n) return -1e8;
    if(output_mode!="onehot") {
        double base=(fitness_metric=="sse" || fitness_metric=="mse") ? -getTrainError() : getClassificationFitness();
        if(fitness_metric=="mse") base/=n;
        return regularizedFitness(base);
    }
    const int h=neuralparser->hiddenCount(), k=categ.size();
    if(h<=0 || k<2) return -1e8;
    if(grammar_weights=="bounded") {
        Data w; neuralparser->getWeights(w);
        for(int j=0;j<h;++j) {
            for(int d=0;d<dimension;++d) if(std::abs(w[j*(dimension+2)+1+d])>grammar_hidden_bound+1e-10) return -1e8;
            if(std::abs(w[j*(dimension+2)+dimension+1])>grammar_bias_bound+1e-10) return -1e8;
        }
        for(const auto &a:neuralparser->getOutputWeights()) for(double v:a) if(std::abs(v)>grammar_output_bound+1e-10) return -1e8;
    }
    const bool dsp=saturation_method!="none" && saturation_lambda>0;
    const auto &mask=maskFor(h);
    const bool squared=fitness_metric=="sse" || fitness_metric=="mse";
    const bool ce=fitness_metric=="cross_entropy";
    Data y,z,tp(k,0),actual(k,0),predicted(k,0);
    double loss=0,penalty=0,correct=0;
    for(size_t i=0;i<n;++i) {
        if(!neuralparser->evalOutputs(train_xpoint[i],y,dsp?&z:nullptr) || y.size()!=size_t(k)) return -1e8;
        int truth=-1; for(int j=0;j<k;++j) if(fabs(train_ypoint[i]-categ[j])<1e-7) truth=j;
        if(truth<0) return -1e8;
        if(squared) { for(int j=0;j<k;++j) { double d=y[j]-double(j==truth); loss+=d*d; } }
        else if(ce) { double m=*std::max_element(y.begin(),y.end()), sum=0; for(double v:y) sum+=std::exp(v-m); loss+=(m-y[truth])+std::log(sum); }
        else { int guess=std::max_element(y.begin(),y.end())-y.begin(); actual[truth]++; predicted[guess]++; if(guess==truth) {tp[truth]++;correct++;} }
        if(dsp) for(int j=0;j<h;++j) if(mask[j]) { double e=std::max(0.0,std::abs(z[j])-saturation_f); penalty+=e*e; }
    }
    double base=squared||ce?-loss:classScore(tp,actual,predicted,correct,n);
    if(fitness_metric=="mse") base/=double(n)*k;
    if(ce) base/=n;
    if(dsp) base-=saturation_lambda*penalty/(double(n)*h);
    if(l2_alpha>0) base-=l2_alpha*neuralparser->weightL2();
    if(l2_output_alpha>0) base-=l2_output_alpha*neuralparser->outputL2();
    return std::isfinite(base)?std::max(-1e8,base):-1e8;
}


// Fixed-length Lamarckian Adam refinement. CE is a smooth surrogate for
// classification metrics; squared losses use their own analytic gradient.
bool NNCNeuralProgram::improveOnehot(vector<int>& genome) {
    const double original=fitness(genome);
    if(original<=-1e8) return false;
    Data w; neuralparser->getWeights(w);
    auto a=neuralparser->getOutputWeights();
    const int H=neuralparser->hiddenCount(), K=categ.size(), D=dimension;
    const size_t N=isvalidation?4*train_xpoint.size()/5:train_xpoint.size();
    if(!N || H<1 || K<2 || a.size()!=size_t(H)) return false;
    vector<vector<int>> active(H);
    Data p; // per node: K output weights, active input weights, bias
    for(int j=0;j<H;++j) {
        if(a[j].size()!=size_t(K)) return false;
        p.insert(p.end(),a[j].begin(),a[j].end());
        for(int d=0;d<D;++d) if(w[j*(D+2)+1+d]!=0) {
            active[j].push_back(d); p.push_back(w[j*(D+2)+1+d]);
        }
        if(active[j].empty()) return false;
        p.push_back(w[j*(D+2)+D+1]);
    }
    vector<size_t> offset(H); size_t off=0;
    for(int j=0;j<H;++j) {offset[j]=off; off+=K+active[j].size()+1;}
    Data m(p.size(),0),v(p.size(),0),g(p.size()),h(H),z(H),y(K),delta(K);
    const bool sq=fitness_metric=="sse" || fitness_metric=="mse";
    const auto &mask=maskFor(H);
    double best=original; vector<int> winner=genome;
    vector<bool> enabled(p.size(),true);
    for(int j=0;j<H;++j) for(size_t q=offset[j];q<offset[j]+K+active[j].size()+1;++q) {
        bool output=q<offset[j]+K;
        enabled[q]=onehot_local_target=="all" || (output && onehot_local_target=="output") || (!output && onehot_local_target=="hidden");
    }
    auto ce=[&](){
        double loss=0;
        for(size_t i=0;i<N;++i) {
            int truth=-1; for(int k=0;k<K;++k) if(std::abs(train_ypoint[i]-categ[k])<1e-7) truth=k;
            if(truth<0) return std::numeric_limits<double>::quiet_NaN();
            Data logits(K,0);
            for(int j=0;j<H;++j) {
                size_t b=offset[j]; double zz=p[b+K+active[j].size()];
                for(size_t q=0;q<active[j].size();++q) zz+=p[b+K+q]*train_xpoint[i][active[j][q]];
                double hh=1/(1+std::exp(-zz));
                for(int k=0;k<K;++k) logits[k]+=p[b+k]*hh;
            }
            double mx=*std::max_element(logits.begin(),logits.end()),sum=0;
            for(double l:logits) sum+=std::exp(l-mx);
            loss+=mx-logits[truth]+std::log(sum);
        }
        return loss/N;
    };
    printf("ONEHOT LOCAL CE BEFORE %.10g\n",ce());
    int encoded=0, rejected=0;
    auto encode=[&](vector<int>& out,int decimals)->bool {
        vector<int> codons;
        auto number=[&](double value,int bound)->bool {
            if(grammar_weights=="bounded") {
                if(!std::isfinite(value)) return false;
                long long scale=1; for(int i=0;i<grammar_decimals;++i) scale*=10;
                long long q=std::llround(std::min(double(bound),std::abs(value))*scale);
                int integer=int(q/scale); long long fraction=q%scale;
                codons.push_back(value<0?1:0); codons.push_back(integer);
                if(integer<bound) for(long long place=scale/10;place;place/=10) codons.push_back(int(fraction/place%10));
                return true;
            }
            if(!std::isfinite(value) || std::abs(value)>1e12) return false;
            char buf[64]; snprintf(buf,sizeof(buf),"%.*f",decimals,std::abs(value));
            string s(buf); size_t dot=s.find('.'); if(dot==string::npos) return false;
            while(s.size()>dot+2 && s.back()=='0') s.pop_back();
            codons.push_back(value<0?1:0);
            for(size_t i=0;i<dot;++i) {codons.push_back(i+1<dot?1:0);codons.push_back(s[i]-'0');}
            for(size_t i=dot+1;i<s.size();++i) {codons.push_back(i+1<s.size()?1:0);codons.push_back(s[i]-'0');}
            return true;
        };
        for(int j=0;j<H;++j) {
            size_t b=offset[j]; codons.push_back(j+1<H?1:0); codons.push_back(0);
            for(int k=0;k<K;++k) if(!number(p[b+k],grammar_output_bound)) return false;
            for(size_t q=0;q<active[j].size();++q) {
                codons.push_back(q+1<active[j].size()?1:0);
                if(!number(p[b+K+q],grammar_hidden_bound)) return false;
                codons.push_back(active[j][q]);
            }
            if(!number(p[b+K+active[j].size()],grammar_bias_bound)) return false;
        }
        if(codons.size()>genome.size()) { printf("ONEHOT LOCAL ENCODING FAIL required=%zu available=%zu decimals=%d\n",codons.size(),genome.size(),decimals); return false; }
        out=genome; std::copy(codons.begin(),codons.end(),out.begin()); return true;
    };
    for(int step=1;step<=onehot_local_budget;++step) {
        std::fill(g.begin(),g.end(),0.0);
        for(size_t i=0;i<N;++i) {
            int truth=-1; for(int k=0;k<K;++k) if(std::abs(train_ypoint[i]-categ[k])<1e-7) truth=k;
            if(truth<0) return false;
            std::fill(y.begin(),y.end(),0.0);
            for(int j=0;j<H;++j) {
                size_t b=offset[j]; z[j]=p[b+K+active[j].size()];
                for(size_t q=0;q<active[j].size();++q) z[j]+=p[b+K+q]*train_xpoint[i][active[j][q]];
                h[j]=1.0/(1.0+std::exp(-z[j]));
                for(int k=0;k<K;++k) y[k]+=p[b+k]*h[j];
            }
            if(sq) for(int k=0;k<K;++k) delta[k]=2*(y[k]-double(k==truth))/(fitness_metric=="mse"?double(N)*K:1.0);
            else {
                double mx=*std::max_element(y.begin(),y.end()),sum=0;
                for(int k=0;k<K;++k) {delta[k]=std::exp(y[k]-mx);sum+=delta[k];}
                for(int k=0;k<K;++k) delta[k]=(delta[k]/sum-double(k==truth))/N;
            }
            for(int j=0;j<H;++j) {
                size_t b=offset[j]; double dz=0;
                for(int k=0;k<K;++k) {g[b+k]+=delta[k]*h[j];dz+=delta[k]*p[b+k];}
                dz*=h[j]*(1-h[j]);
                if(saturation_method!="none" && mask[j] && std::abs(z[j])>saturation_f)
                    dz+=2*saturation_lambda*(z[j]>0?1:-1)*(std::abs(z[j])-saturation_f)/(double(N)*H);
                for(size_t q=0;q<active[j].size();++q) g[b+K+q]+=dz*train_xpoint[i][active[j][q]];
                g[b+K+active[j].size()]+=dz;
            }
        }
        for(int j=0;j<H;++j) {
            size_t b=offset[j];
            for(int k=0;k<K;++k) g[b+k]+=2*(l2_alpha+l2_output_alpha)*p[b+k];
            for(size_t q=0;q<active[j].size();++q) g[b+K+q]+=2*l2_alpha*p[b+K+q];
        }
        double norm=0;
        for(size_t q=0;q<p.size();++q) if(enabled[q]) norm=std::hypot(norm,g[q]);
        if(step==1 || step%10==0 || step==onehot_local_budget) printf("ONEHOT LOCAL GRADIENT step=%d norm=%.10g\n",step,norm);
        bool finite=true;
        for(size_t q=0;q<p.size();++q) {
            if(!enabled[q]) continue;
            if(!std::isfinite(g[q])) {finite=false;break;}
            m[q]=.9*m[q]+.1*g[q];v[q]=.999*v[q]+.001*g[q]*g[q];
            p[q]-=onehot_local_lr*(m[q]/(1-std::pow(.9,step)))/(std::sqrt(v[q]/(1-std::pow(.999,step)))+1e-8);
            if(!std::isfinite(p[q])) {finite=false;break;}
            if(grammar_weights=="bounded") {
                size_t j=std::upper_bound(offset.begin(),offset.end(),q)-offset.begin()-1;
                size_t relative=q-offset[j];
                double bound=relative<size_t(K)?grammar_output_bound:(relative==size_t(K)+active[j].size()?grammar_bias_bound:grammar_hidden_bound);
                p[q]=std::max(-bound,std::min(bound,p[q]));
            }
        }
        if(!finite) { printf("ONEHOT LOCAL NONFINITE step=%d\n",step); break; }
        if(step%10==0 || step==onehot_local_budget) {
            vector<int> candidate;
            printf("ONEHOT LOCAL CE AFTER step=%d ce=%.10g\n",step,ce());
            const int high=grammar_weights=="bounded"?grammar_decimals:onehot_encoding_max_decimals;
            const int low=grammar_weights=="bounded"?grammar_decimals:onehot_encoding=="fixed"?onehot_encoding_max_decimals:onehot_encoding_min_decimals;
            for(int decimals=high;decimals>=low;--decimals) {
                if(encode(candidate,decimals)) {
                    ++encoded;
                    double score=fitness(candidate);
                    printf("ONEHOT LOCAL ENCODING SUCCESS step=%d decimals=%d fitness=%.10g\n",step,decimals,score);
                    if(score>best) {best=score;winner=candidate;}
                } else { ++rejected; printf("ONEHOT LOCAL ENCODING REJECT step=%d decimals=%d\n",step,decimals); }
            }
        }
    }
    printf("ONEHOT LOCAL SUMMARY encoded=%d rejected=%d original=%.10g best=%.10g accepted=%d\n",encoded,rejected,original,best,int(best>original));
    genome=winner; fitness(genome); return best>original;
}
