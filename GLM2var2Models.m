runningtime=cputime;  %record computation time

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%      MODEL & DESIGN SPACE SET UP                 %        
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Two variables: x1, x2; 2 GLM (logistic) models
% x1 in [0, 2] 
% x2 in [0, 2]
%P(x,theta)=exp(theta1+theta2*x1+theta3*x2+theta4*x1*x2)/
%   (1+exp(theta1+theta2*x1+theta3*x2+theta4*x1*x2))

N1 = 41; %number of unique values for x1 and x2
N = N1^2 %number of points in discrete design space

[dp1 dp2] = ndgrid(linspace(0, 2, N1), linspace(0, 2, N1));
dp = [dp1(:) dp2(:)]; %Discrete design space S_N

% Saving z(x, thetastar) and z(x, thetastar)*z(x, thetastar)'
% for each x in design points for the GLM model 
%  1, x1, x2, x1*x2
all_z_vectors = [ones(N, 1)  ...
            dp dp(:, 1).*dp(:, 2)];
theta1=[-2 3 2 1]; %Model 1 parameter value
theta2=[-2 3 4 1]; %Model 2 parameter value
expM1=exp(theta1(1)+theta1(2)*dp(:,1)+theta1(3)*dp(:,2) ...
    +theta1(4)*dp(:, 1).*dp(:, 2));
expM2=exp(theta2(1)+theta2(2)*dp(:,1)+theta2(3)*dp(:,2) ...
    +theta2(4)*dp(:, 1).*dp(:, 2));
 
num_params = size(all_z_vectors, 2);
q=num_params;

%sizes for the information matrices
q1 = size(all_z_vectors, 2);  
q2 = size(all_z_vectors, 2);
 
    A1i=zeros(q1,q1,N);  %Model 1: information matrix
    for i=1:N
    f0=all_z_vectors(i,:);
    f01=expM1(i)/(1+expM1(i))^2;
    A1i(:,:,i)=f01*f0'*f0;
    end

    A2i=zeros(q2,q2,N);  %Model 2: information matrix
    for i=1:N
    f0=all_z_vectors(i,:);
    f02=expM2(i)/(1+expM2(i))^2;
    A2i(:,:,i)=f02*f0'*f0;
    end     

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%           COMPUTING SINGLE-OBJECTIVE             %
%            OPTIMAL DESIGNS via CVX               %
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

tol=1e-4; % Treat weights of smaller than tol as 0

%Compute D-optimal designs for the two models
%Model 1
cvx_begin
    variable D_opt_w1(N)
    expression inf1(q1, q1)
    
    for j = 1:N 
        inf1 = inf1 + D_opt_w1(j)*A1i(:,:,j);
    end
    
    maximize ( det_rootn(inf1))   

    0 <= D_opt_w1 <= 1;
    sum(D_opt_w1) == 1;
cvx_end

%Display the D-optimal design
Dopt_d1=[dp(find(D_opt_w1>tol),:) ...
    D_opt_w1(find(D_opt_w1>tol))]
 
Dloss1 =(det(inf1))^(1/q1);
 
%Model 2
cvx_begin     
    variable D_opt_w2(N)
    expression inf2(q2, q2)
    
    for j = 1:N 
        inf2 = inf2 + D_opt_w2(j)*A2i(:,:,j);
    end
    
    maximize ( det_rootn(inf2))   

    0 <= D_opt_w2 <= 1;
    sum(D_opt_w2) == 1;
cvx_end

%Display the D-optimal design
Dopt_d2=[dp(find(D_opt_w2>tol),:) ...
    D_opt_w2(find(D_opt_w2>tol))]
 
Dloss2 =(det(inf2))^(1/q2);
 
%%%%%%%%%%%Compute the efficiency values for the two models
%using D_opt_w1,D_opt_w2, 
Eff=zeros(2,5);
%for D_opt_w1
I1=zeros(q1,q1);
I2=zeros(q2,q2);
 
for j=1:N
    I1=I1+D_opt_w1(j)*A1i(:,:,j);
    I2=I2+D_opt_w1(j)*A2i(:,:,j);     
end 

Eff(1,1)=(det(I1))^(1/q1)/Dloss1;
Eff(2,1)=(det(I2))^(1/q2)/Dloss2;
 
%for D_opt_w2
I1=zeros(q1,q1);
I2=zeros(q2,q2);
 
for j=1:N
    I1=I1+D_opt_w2(j)*A1i(:,:,j);
    I2=I2+D_opt_w2(j)*A2i(:,:,j);    
end 

Eff(1,2)=(det(I1))^(1/q1)/Dloss1;
Eff(2,2)=(det(I2))^(1/q2)/Dloss2;
 
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%Compute the compound optimal design
%with 1/2, 1/2 combination
a1=1/2;
a2=1/2;
 
cvx_begin
    variable D_opt_w4(N)
    expression inf1(q1, q1)
    expression inf2(q2, q2)
    
    for j = 1:N 
        inf1 = inf1 + D_opt_w4(j)*A1i(:,:,j);
        inf2 = inf2 + D_opt_w4(j)*A2i(:,:,j);     
    end
    
    maximize ( a1*det_rootn(inf1)/Dloss1 + ...
        a2*det_rootn(inf2)/Dloss2  )   

    0 <= D_opt_w4 <= 1;
    sum(D_opt_w4) == 1;
cvx_end

%Display the COM-optimal design
Dopt_d4=[dp(find(D_opt_w4>tol),:) ...
    D_opt_w4(find(D_opt_w4>tol))]
 
Eff(1,3) =(det(inf1))^(1/q1)/Dloss1;
Eff(2,3) =(det(inf2))^(1/q2)/Dloss2;
 
%%%Compute the maximin optimal design
cvx_begin
    variable D_opt_w7(N)
    variable t
    expression inf1(q1, q1)
    expression inf2(q2, q2)
     
    for j = 1:N 
        inf1 = inf1 + D_opt_w7(j)*A1i(:,:,j);
        inf2 = inf2 + D_opt_w7(j)*A2i(:,:,j);     
    end
    
    maximize (  t )   
    det_rootn(inf1) >= t*Dloss1;
    det_rootn(inf2) >= t*Dloss2;
     
    0 <= D_opt_w7 <= 1;
    sum(D_opt_w7) == 1;
    t>=0;
cvx_end

%Display the MME-optimal design
Dopt_d7=[dp(find(D_opt_w7>tol),:) ...
    D_opt_w7(find(D_opt_w7>tol))]

Eff(1,4) =(det(inf1))^(1/q1)/Dloss1;
Eff(2,4) =(det(inf2))^(1/q2)/Dloss2;
 
   invinf1=inv(inf1);
   invinf2=inv(inf2);
    
%%%%%%%%Equivalence theorem results%%%%%%%%%
cvx_begin
    variable eta7(2)

    minimize (sum(eta7))
    
for j=1:N
    d01=trace(invinf1*A1i(:,:,j))/q1-1;
    d02=trace(invinf2*A2i(:,:,j))/q2-1;
     
    eta7(1)*Eff(1,4)*d01+eta7(2)*Eff(2,4)*d02...
         <= tol; 
end

    eta7 >= 0;
    sum(eta7) == 1;
cvx_end

dd7=zeros(1,N);
   
for j=1:N
    d01=trace(invinf1*A1i(:,:,j))/q1-1;
    d02=trace(invinf2*A2i(:,:,j))/q2-1;
     
    dd7(1,j)=eta7(1)*Eff(1,4)*d01+eta7(2)*Eff(2,4)*d02;
end

%%%Compute the efficiency constrained optimal design
%with e2=0.95,  combination 
e2=0.95;  %0.9021
%e2=0.9021;  %connection between MME and EFC designs; works!  
cvx_begin
    variable D_opt_w9(N)
    expression inf1(q1, q1)
    expression inf2(q2, q2)
     
    for j = 1:N 
        inf1 = inf1 + D_opt_w9(j)*A1i(:,:,j);
        inf2 = inf2 + D_opt_w9(j)*A2i(:,:,j);
         
    end
    
    maximize (  det_rootn(inf1) )   
     
    det_rootn(inf2) >= e2*Dloss2;
     
    0 <= D_opt_w9 <= 1;
    sum(D_opt_w9) == 1;
cvx_end

%Display the EFC-optimal design
Dopt_d9=[dp(find(D_opt_w9>tol),:) ...
    D_opt_w9(find(D_opt_w9>tol))]

Eff(1,5) =(det(inf1))^(1/q1)/Dloss1;
Eff(2,5) =(det(inf2))^(1/q2)/Dloss2;

   invinf1=inv(inf1);
   invinf2=inv(inf2);
   
%%%%%%%%Equivalence theorem results%%%%%%%%%
cvx_begin 
    variable eta9(2)

    minimize (sum(eta9))
    
    eta9(1) == 1;
for j=1:N
    d01=trace(invinf1*A1i(:,:,j))/q1-1;
    d02=trace(invinf2*A2i(:,:,j))/q2-1;
     
    eta9(1)*Eff(1,5)*d01+eta9(2)*Eff(2,5)*d02 ...
          <= tol; 
end

    eta9 >= 0;   
cvx_end

dd9=zeros(1,N);
   eta99=eta9/sum(eta9);
for j=1:N
    d01=trace(invinf1*A1i(:,:,j))/q1-1;
    d02=trace(invinf2*A2i(:,:,j))/q2-1;
     
    dd9(1,j)=eta99(1)*Eff(1,5)*d01+eta99(2)*Eff(2,5)*d02;
     
end

Effresult=Eff
eta9=eta9  %Equivalence theorem result for EFC-optimal
eta99=eta99
eta7=eta7  %Equivalence theorem result for MME-optimal  
%Computation time
resulttime=cputime-runningtime  
%%%%%%%%%%%%%%%%END

