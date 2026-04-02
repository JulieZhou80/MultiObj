runningtime=cputime;  %record computation time

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%      MODEL & DESIGN SPACE SET UP                 %        
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% One variable: x  in [-1, 1] 
% Polynomial regression models with degrees 2,3,4   
% Compute various optimal designs  

N = 201; %number of points in the discrete design space S_N
dp = ndgrid(linspace(-1, 1, N)); %Equally spaced points in S_N

% Vectors for computing information matrices below
% y ~ 1 + x+ x^2 Model 1
% y ~ 1 + x+ x^2+ x^3 Model 2
% y ~ 1 + x+ x^2+ x^3 + x^4 Model 3 
all_z_vectors1 = [ones(N, 1) dp dp.^2];
all_z_vectors2 = [ones(N, 1) dp dp.^2 dp.^3];
all_z_vectors3 = [ones(N, 1) dp dp.^2 dp.^3 dp.^4];

%sizes for the information matrices
q1 = size(all_z_vectors1, 2);  
q2 = size(all_z_vectors2, 2);
q3 = size(all_z_vectors3, 2);

    A1i=zeros(q1,q1,N);  %Model 1: information matrix
    for i=1:N
    f0=all_z_vectors1(i,:);
    A1i(:,:,i)=f0'*f0;
    end

    A2i=zeros(q2,q2,N);  %Model 2: information matrix
    for i=1:N
    f0=all_z_vectors2(i,:);
    A2i(:,:,i)=f0'*f0;
    end

    A3i=zeros(q3,q3,N);  %Model 3: information matrix
    for i=1:N
    f0=all_z_vectors3(i,:);
    A3i(:,:,i)=f0'*f0;
    end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%           COMPUTING SINGLE-OBJECTIVE             %
%            OPTIMAL DESIGNS via CVX               %
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

tol=1e-4; % Treat weights of smaller than tol as 0

%Compute D-optimal designs for the three models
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
Dopt_d1=[dp(find(D_opt_w1>tol)) ...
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
Dopt_d2=[dp(find(D_opt_w2>tol)) ...
    D_opt_w2(find(D_opt_w2>tol))]
 
Dloss2 =(det(inf2))^(1/q2);
 
%Model 3
cvx_begin
    variable D_opt_w3(N)
    expression inf3(q3, q3)
    
    for j = 1:N 
        inf3 = inf3 + D_opt_w3(j)*A3i(:,:,j);
    end
    
    maximize ( det_rootn(inf3))   

    0 <= D_opt_w3 <= 1;
    sum(D_opt_w3) == 1;
cvx_end

%Display the D-optimal design
Dopt_d3=[dp(find(D_opt_w3>tol)) ...
    D_opt_w3(find(D_opt_w3>tol))]

Dloss3 =(det(inf3))^(1/q3);
 
%%%%%%%%%%%Compute the efficiency values for the three models
%using D_opt_w1,D_opt_w2,D_opt_w3

Eff=zeros(3,10);
%for D_opt_w1
I1=zeros(q1,q1);
I2=zeros(q2,q2);
I3=zeros(q3,q3);

for j=1:N
    I1=I1+D_opt_w1(j)*A1i(:,:,j);
    I2=I2+D_opt_w1(j)*A2i(:,:,j);
    I3=I3+D_opt_w1(j)*A3i(:,:,j);
end;

Eff(1,1)=(det(I1))^(1/q1)/Dloss1;
Eff(2,1)=(det(I2))^(1/q2)/Dloss2;
Eff(3,1)=(det(I3))^(1/q3)/Dloss3;

%for D_opt_w2
I1=zeros(q1,q1);
I2=zeros(q2,q2);
I3=zeros(q3,q3);

for j=1:N
    I1=I1+D_opt_w2(j)*A1i(:,:,j);
    I2=I2+D_opt_w2(j)*A2i(:,:,j);
    I3=I3+D_opt_w2(j)*A3i(:,:,j);
end;

Eff(1,2)=(det(I1))^(1/q1)/Dloss1;
Eff(2,2)=(det(I2))^(1/q2)/Dloss2;
Eff(3,2)=(det(I3))^(1/q3)/Dloss3;

%for D_opt_w3
I1=zeros(q1,q1);
I2=zeros(q2,q2);
I3=zeros(q3,q3);

for j=1:N
    I1=I1+D_opt_w3(j)*A1i(:,:,j);
    I2=I2+D_opt_w3(j)*A2i(:,:,j);
    I3=I3+D_opt_w3(j)*A3i(:,:,j);
end;

Eff(1,3)=(det(I1))^(1/q1)/Dloss1;
Eff(2,3)=(det(I2))^(1/q2)/Dloss2;
Eff(3,3)=(det(I3))^(1/q3)/Dloss3;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%Compute the compound optimal design
%with 1/3,1/3,1/3 combination
a1=1/3;
a2=1/3;
a3=1/3;

cvx_begin
    variable D_opt_w4(N)
    expression inf1(q1, q1)
    expression inf2(q2, q2)
    expression inf3(q3, q3)
    
    for j = 1:N 
        inf1 = inf1 + D_opt_w4(j)*A1i(:,:,j);
        inf2 = inf2 + D_opt_w4(j)*A2i(:,:,j);
        inf3 = inf3 + D_opt_w4(j)*A3i(:,:,j);
    end
    
    maximize ( a1*det_rootn(inf1)/Dloss1 + ...
        a2*det_rootn(inf2)/Dloss2+a3*det_rootn(inf3)/Dloss3 )   

    0 <= D_opt_w4 <= 1;
    sum(D_opt_w4) == 1;
cvx_end

%Display the COM-optimal design
Dopt_d4=[dp(find(D_opt_w4>tol)) ...
    D_opt_w4(find(D_opt_w4>tol))]
 
Eff(1,4) =(det(inf1))^(1/q1)/Dloss1;
Eff(2,4) =(det(inf2))^(1/q2)/Dloss2;
Eff(3,4) =(det(inf3))^(1/q3)/Dloss3;

%%%Compute the maximin optimal design
cvx_begin
    variable D_opt_w7(N)
    variable t
    expression inf1(q1, q1)
    expression inf2(q2, q2)
    expression inf3(q3, q3)
    
    for j = 1:N 
        inf1 = inf1 + D_opt_w7(j)*A1i(:,:,j);
        inf2 = inf2 + D_opt_w7(j)*A2i(:,:,j);
        inf3 = inf3 + D_opt_w7(j)*A3i(:,:,j);
    end
    
    maximize (  t )   
    det_rootn(inf1) >= t*Dloss1;
    det_rootn(inf2) >= t*Dloss2;
    det_rootn(inf3) >= t*Dloss3;
    0 <= D_opt_w7 <= 1;
    sum(D_opt_w7) == 1;
    t>=0;
cvx_end

%Display the MME-optimal design
Dopt_d7=[dp(find(D_opt_w7>tol)) ...
    D_opt_w7(find(D_opt_w7>tol))]

Eff(1,7) =(det(inf1))^(1/q1)/Dloss1;
Eff(2,7) =(det(inf2))^(1/q2)/Dloss2;
Eff(3,7) =(det(inf3))^(1/q3)/Dloss3;

   invinf1=inv(inf1);
   invinf2=inv(inf2);
   invinf3=inv(inf3);

%%%%%%%%Equivalence theorem results%%%%%%%%%
cvx_begin
    variable eta7(3)

    minimize (sum(eta7))
    
for j=1:N
    d01=trace(invinf1*A1i(:,:,j))/q1-1;
    d02=trace(invinf2*A2i(:,:,j))/q2-1;
    d03=trace(invinf3*A3i(:,:,j))/q3-1;
    eta7(1)*Eff(1,7)*d01+eta7(2)*Eff(2,7)*d02+...
        eta7(3)*Eff(3,7)*d03 <= tol; 
end

    eta7 >= 0;
    sum(eta7) == 1;
cvx_end

dd7=zeros(1,N);
   
for j=1:N
    d01=trace(invinf1*A1i(:,:,j))/q1-1;
    d02=trace(invinf2*A2i(:,:,j))/q2-1;
    d03=trace(invinf3*A3i(:,:,j))/q3-1;
    dd7(1,j)=eta7(1)*Eff(1,7)*d01+eta7(2)*Eff(2,7)*d02+ ...
     eta7(3)*Eff(3,7)*d03;
end

%%%Compute the efficiency constrained optimal design
%with e2=0.95, e3=0.95 combination 
e2=0.95;
e3=0.95;

cvx_begin
    variable D_opt_w9(N)
    expression inf1(q1, q1)
    expression inf2(q2, q2)
    expression inf3(q3, q3)
    
    for j = 1:N 
        inf1 = inf1 + D_opt_w9(j)*A1i(:,:,j);
        inf2 = inf2 + D_opt_w9(j)*A2i(:,:,j);
        inf3 = inf3 + D_opt_w9(j)*A3i(:,:,j);
    end
    
    maximize (  det_rootn(inf1) )   
     
    det_rootn(inf2) >= e2*Dloss2;
    det_rootn(inf3) >= e3*Dloss3;
    0 <= D_opt_w9 <= 1;
    sum(D_opt_w9) == 1;
cvx_end

%Display the EFC-optimal design
Dopt_d9=[dp(find(D_opt_w9>tol)) ...
    D_opt_w9(find(D_opt_w9>tol))]

Eff(1,9) =(det(inf1))^(1/q1)/Dloss1;
Eff(2,9) =(det(inf2))^(1/q2)/Dloss2;
Eff(3,9) =(det(inf3))^(1/q3)/Dloss3;

   invinf1=inv(inf1);
   invinf2=inv(inf2);
   invinf3=inv(inf3);

%%%%%%%%Equivalence theorem results%%%%%%%%%
cvx_begin 
    variable eta9(3)

    minimize (sum(eta9))
    
    eta9(1) == 1;
for j=1:N
    d01=trace(invinf1*A1i(:,:,j))/q1-1;
    d02=trace(invinf2*A2i(:,:,j))/q2-1;
    d03=trace(invinf3*A3i(:,:,j))/q3-1;
    eta9(1)*Eff(1,9)*d01+eta9(2)*Eff(2,9)*d02+...
        eta9(3)*Eff(3,9)*d03 <= tol; 
end

    eta9 >= 0;   
cvx_end

dd9=zeros(1,N);
   eta99=eta9/sum(eta9);
for j=1:N
    d01=trace(invinf1*A1i(:,:,j))/q1-1;
    d02=trace(invinf2*A2i(:,:,j))/q2-1;
    d03=trace(invinf3*A3i(:,:,j))/q3-1;
    dd9(1,j)=eta99(1)*Eff(1,9)*d01+eta99(2)*Eff(2,9)*d02+...
    eta99(3)*Eff(3,9)*d03;
end

Effresult=Eff
eta9=eta9  %Equivalence theorem result for EFC-optimal
eta99=eta99
eta7=eta7  %Equivalence theorem result for MME-optimal  
%Computation time
resulttime=cputime-runningtime  
%%%%%%%%%%%%%%%%END
